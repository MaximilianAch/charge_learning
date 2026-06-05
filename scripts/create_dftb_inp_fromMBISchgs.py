
import numpy as np
from pathlib import Path
import re
from charge_learning.ml.periodic_table import NUM_VALENCE_ELECTRONS

from create_dftb_inp_fromMLchgs import modify_hsd_for_initial_charges


def _mbis_to_initial_charges(elements, predicted_charges):
    """
    Convert MBIS net charges to DFTB+ InitialCharges (AllAtomCharges) format.

    MBIS charges are net atomic charges (positive = electron-deficient).
    DFTB+ AllAtomCharges expects net charges in the same convention, so no
    conversion is needed — unlike DFTB Mulliken populations, which require
    subtracting the valence electron count and negating.

    Charge neutrality is enforced by distributing any residual total charge
    equally across all atoms.
    """
    initial_charges = np.array(predicted_charges, dtype=float)
    total_charge = np.sum(initial_charges)

    if abs(total_charge) > 1e-10:
        charge_correction = total_charge / len(initial_charges)
        initial_charges = initial_charges - charge_correction

    return initial_charges, total_charge


def create_dftb_input_from_reference_mbis(mol_data, predicted_charges, output_dir, reference_calcs_dir):
    """
    Create DFTB+ input file from a reference calculation using MBIS (DFT) charges.

    Unlike the DFTB-charge version, MBIS charges are already net atomic charges
    and are written directly to AllAtomCharges without valence-electron conversion.
    """
    mol_id = mol_data['mol_id']
    mol_id_str = str(mol_id).removeprefix('calc_')
    calc_dir = Path(output_dir) / f"calc_{mol_id_str}"
    calc_dir.mkdir(parents=True, exist_ok=True)

    ref_calc_dir = Path(reference_calcs_dir) / f"calc_{mol_id_str}"
    if not ref_calc_dir.exists():
        ref_calc_dir = Path(reference_calcs_dir) / str(mol_id)
    if not ref_calc_dir.exists():
        ref_calc_dir = Path(reference_calcs_dir) / Path(str(mol_id)).name
    if not ref_calc_dir.exists():
        raise ValueError(f"Reference calculation directory not found: {ref_calc_dir}")

    ref_input = ref_calc_dir / "dftb_in.hsd"
    if not ref_input.exists():
        raise ValueError(f"Reference input file not found: {ref_input}")

    elements = mol_data['elements']
    coordinates = mol_data['coordinates']
    n_atoms = mol_data['n_atoms']
    is_periodic = mol_data.get('is_periodic', False)
    lattice_origin = mol_data.get('lattice_origin', None)
    lattice_vectors = mol_data.get('lattice_vectors', None)

    unique_elements = sorted(list(set(elements)))
    type_map = {elem: i+1 for i, elem in enumerate(unique_elements)}

    gen_file = calc_dir / "geometry.gen"
    with open(gen_file, 'w') as f:
        system_type = 'S' if is_periodic else 'C'
        f.write(f"{n_atoms} {system_type}\n")
        f.write(" ".join(unique_elements) + "\n")

        for i, (elem, coord) in enumerate(zip(elements, coordinates)):
            type_id = type_map[elem]
            f.write(f"{i+1:5d} {type_id:2d} {coord[0]:15.10f} {coord[1]:15.10f} {coord[2]:15.10f}\n")

        if is_periodic and lattice_origin is not None and lattice_vectors is not None:
            f.write(f"{lattice_origin[0]:24.15f} {lattice_origin[1]:24.15f} {lattice_origin[2]:24.15f}\n")
            for vec in lattice_vectors:
                f.write(f"{vec[0]:24.15f} {vec[1]:24.15f} {vec[2]:24.15f}\n")

    initial_charges, total_charge = _mbis_to_initial_charges(elements, predicted_charges)

    with open(ref_input, 'r') as f:
        ref_content = f.read()

    modified_content = modify_hsd_for_initial_charges(ref_content, initial_charges)

    output_input = calc_dir / "dftb_in.hsd"
    with open(output_input, 'w') as f:
        f.write(modified_content)

    charge_info_file = calc_dir / "ml_charges_info.txt"
    with open(charge_info_file, 'w') as f:
        f.write(f"ML predicted MBIS charges for molecule {mol_id}\n")
        f.write(f"Reference calculation: {ref_calc_dir}\n")
        f.write(f"Original MBIS charge sum: {np.sum(predicted_charges):.8f}\n")
        f.write(f"Initial charge sum (normalized): {np.sum(initial_charges):.8f}\n")
        f.write(f"Net charge removed: {total_charge:.8f}\n")
        f.write("Atom charges (Original MBIS / Normalized Initial for DFTB+):\n")
        for i, (elem, orig_charge, init_charge) in enumerate(zip(elements, predicted_charges, initial_charges)):
            f.write(f"{i+1:4d} {elem:2s} {orig_charge:12.8f} / {init_charge:12.8f}\n")

    return calc_dir
