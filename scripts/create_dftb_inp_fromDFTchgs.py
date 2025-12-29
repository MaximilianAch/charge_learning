
import numpy as np
from pathlib import Path

def create_dftb_input(mol_data, predicted_charges, output_dir):
    """Create demo DFTB+ input file with ML charges"""
    mol_id = mol_data['mol_id']
    calc_dir = Path(output_dir) / f"calc_{mol_id}"
    calc_dir.mkdir(parents=True, exist_ok=True)

    # Create geometry file
    gen_file = calc_dir / "geometry.gen"
    elements = mol_data['elements']
    coordinates = mol_data['coordinates']
    n_atoms = mol_data['n_atoms']

    unique_elements = sorted(list(set(elements)))
    type_map = {elem: i+1 for i, elem in enumerate(unique_elements)}

    with open(gen_file, 'w') as f:
        f.write(f"{n_atoms} C\n")
        f.write(" ".join(unique_elements) + "\n")

        for i, (elem, coord) in enumerate(zip(elements, coordinates)):
            type_id = type_map[elem]
            f.write(f"{i+1:5d} {type_id:2d} {coord[0]:15.10f} {coord[1]:15.10f} {coord[2]:15.10f}\n")

    # Create DFTB+ input with ML charges
    input_file = calc_dir / "dftb_in.hsd"

    # Convert DFTB charges to initial charges (subtract neutral valence electron count)
    neutral_charges = {'H': 1, 'C': 6, 'N': 7, 'O': 8}  # Valence electrons for DFTB
    initial_charges = []

    for elem, pred_charge in zip(elements, predicted_charges):
        if elem in neutral_charges:
            # Convert DFTB charge to deviation from neutral
            # initial_charge = pred_charge - neutral_charges[elem] ### already correct for DFT from QM9 dataset
            initial_charge = pred_charge # - neutral_charges[elem] ### already correct for DFT from QM9 dataset
            initial_charges.append(initial_charge)
        else:
            # Fallback for unexpected elements
            initial_charges.append(pred_charge)

    # Normalize charges to ensure charge neutrality
    initial_charges = np.array(initial_charges)
    total_charge = np.sum(initial_charges)

    if abs(total_charge) > 1e-10:  # Only normalize if there's significant net charge
        # Distribute excess charge equally among all atoms
        charge_correction = total_charge / len(initial_charges)
        initial_charges = initial_charges - charge_correction
        # print(f"  Normalized charges: removed {total_charge:.8f} excess charge")

    # initial_charges = - initial_charges # already correct for DFT from QM9 dataset

    with open(input_file, 'w') as f:
        f.write('Geometry = GenFormat {\n')
        f.write('<<< "geometry.gen"\n')
        f.write('}\n\n')

        f.write('Driver = {}\n\n')

        f.write('Hamiltonian = DFTB {\n')
        f.write('  Scc = Yes\n')
        f.write('  InitialCharges = {\n')
        f.write('    AllAtomCharges = {\n')
        for charge in initial_charges:
            f.write(f'      {charge:.8f}\n')
        f.write('    }\n')
        f.write('  }\n')

        # sk_dir = "/home/achmaxim/Research/charge_learning/dftb_params/3ob/skfiles"
        sk_dir = "/home/achmaxim/Research/charge_learning/dftb_params/mio/skfiles/"
        # sk_dir = "/home/achmaxim/Research/charge_learning/dftb_params/PTBP_skfs/"
 
        f.write('SlaterKosterFiles = Type2FileNames{\n')
        f.write(f'    Prefix = {sk_dir}\n')
        f.write('    Separator = "-"\n')
        f.write('    Suffix = ".skf"\n')
        f.write('  }\n')
        f.write('  MaxAngularMomentum {\n')

        angular_momentum = {'H': 's', 'C': 'p', 'N': 'p', 'O': 'p'}
        for atom in unique_elements:
            if atom in angular_momentum:
                f.write(f'    {atom} = "{angular_momentum[atom]}"\n')

        f.write('  }\n')
        f.write('}\n\n')

        f.write('Analysis {\n')
        f.write('  PrintForces = Yes\n')
        f.write('}\n\n')

        f.write('Options {\n')
        f.write('  WriteResultsTag = Yes\n')
        f.write('  WriteChargesAsText = Yes\n')
        f.write('}\n\n')

        f.write('ParserOptions {\n')
        f.write('  ParserVersion = 14\n')
        f.write('}\n')

    # Note: Charges are now embedded directly in the input file using InitialCharges block
    # No separate charges.dat file needed

    # Save ML charge info
    charge_info_file = calc_dir / "ml_charges_demo.txt"
    with open(charge_info_file, 'w') as f:
        f.write(f"ML predicted charges for molecule {mol_id}\n")
        f.write(f"Original DFTB charge sum: {np.sum(predicted_charges):.8f}\n")
        f.write(f"Initial charge sum (normalized): {np.sum(initial_charges):.8f}\n")
        f.write(f"Net charge removed: {total_charge:.8f}\n")
        f.write("Atom charges (Original DFTB / Normalized Initial for DFTB+):\n")
        for i, (elem, orig_charge, init_charge) in enumerate(zip(elements, predicted_charges, initial_charges)):
            f.write(f"{i+1:4d} {elem:2s} {orig_charge:12.8f} / {init_charge:12.8f}\n")

    return calc_dir
