
import numpy as np
from pathlib import Path
import re

def _dft_charges_to_initial(elements, predicted_charges):
    initial_charges = np.array(predicted_charges, dtype=float)
    total_charge = np.sum(initial_charges)
    if abs(total_charge) > 1e-10:
        initial_charges -= total_charge / len(initial_charges)
    return initial_charges, total_charge


def create_dftb_input_from_scratch(mol_data, predicted_charges, output_dir):
    mol_id = mol_data['mol_id']
    mol_id_str = str(mol_id).removeprefix('calc_')
    calc_dir = Path(output_dir) / f"calc_{mol_id_str}"
    calc_dir.mkdir(parents=True, exist_ok=True)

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

    initial_charges, total_charge = _dft_charges_to_initial(elements, predicted_charges)

    input_file = calc_dir / "dftb_in.hsd"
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

        angular_momentum = {'H': 's', 'C': 'p', 'N': 'p', 'O': 'p', 'S': 'p'}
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

    charge_info_file = calc_dir / "ml_charges_demo.txt"
    with open(charge_info_file, 'w') as f:
        f.write(f"DFT predicted charges for molecule {mol_id}\n")
        f.write(f"Original DFT charge sum: {np.sum(predicted_charges):.8f}\n")
        f.write(f"Initial charge sum (normalized): {np.sum(initial_charges):.8f}\n")
        f.write(f"Net charge removed: {total_charge:.8f}\n")
        f.write("Atom charges (Original DFT / Normalized Initial for DFTB+):\n")
        for i, (elem, orig_charge, init_charge) in enumerate(zip(elements, predicted_charges, initial_charges)):
            f.write(f"{i+1:4d} {elem:2s} {orig_charge:12.8f} / {init_charge:12.8f}\n")

    return calc_dir


def create_dftb_input_from_reference(mol_data, predicted_charges, output_dir, reference_calcs_dir):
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
        ref_calc_dir = Path(reference_calcs_dir) / f"nio_struct_{mol_id_str}"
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

    initial_charges, total_charge = _dft_charges_to_initial(elements, predicted_charges)

    with open(ref_input, 'r') as f:
        ref_content = f.read()

    modified_content = modify_hsd_for_initial_charges(ref_content, initial_charges)

    output_input = calc_dir / "dftb_in.hsd"
    with open(output_input, 'w') as f:
        f.write(modified_content)

    charge_info_file = calc_dir / "ml_charges_info.txt"
    with open(charge_info_file, 'w') as f:
        f.write(f"DFT predicted charges for molecule {mol_id}\n")
        f.write(f"Reference calculation: {ref_calc_dir}\n")
        f.write(f"Original DFT charge sum: {np.sum(predicted_charges):.8f}\n")
        f.write(f"Initial charge sum (normalized): {np.sum(initial_charges):.8f}\n")
        f.write(f"Net charge removed: {total_charge:.8f}\n")
        f.write("Atom charges (Original DFT / Normalized Initial for DFTB+):\n")
        for i, (elem, orig_charge, init_charge) in enumerate(zip(elements, predicted_charges, initial_charges)):
            f.write(f"{i+1:4d} {elem:2s} {orig_charge:12.8f} / {init_charge:12.8f}\n")

    return calc_dir


def modify_hsd_for_initial_charges(hsd_content, initial_charges):
    lines = hsd_content.split('\n')
    modified_lines = []

    in_hamiltonian = False
    hamiltonian_indent = 0
    brace_depth = 0
    skip_until_close = 0

    for line in lines:
        stripped = line.strip()

        if skip_until_close > 0:
            skip_until_close += line.count('{') - line.count('}')
            continue

        if re.search(r'<<<\s*["\']([^"\']+)["\']', line):
            line = re.sub(r'<<<\s*["\']([^"\']+)["\']', '<<< "geometry.gen"', line)

        if re.match(r'^Hamiltonian\s*=\s*DFTB\s*{', stripped, re.IGNORECASE):
            in_hamiltonian = True
            hamiltonian_indent = len(line) - len(line.lstrip())
            brace_depth = 1
            modified_lines.append(line)
            continue

        if in_hamiltonian:
            brace_depth += line.count('{') - line.count('}')

            if re.match(r'^(ReadInitialCharges|InitialCharges)\s*=', stripped, re.IGNORECASE):
                if '{' in line:
                    skip_until_close = 1
                continue

            if brace_depth == 0:
                in_hamiltonian = False
                indent = ' ' * (hamiltonian_indent + 2)
                modified_lines.append(f"{indent}InitialCharges = {{")
                modified_lines.append(f"{indent}  AllAtomCharges = {{")
                for charge in initial_charges:
                    modified_lines.append(f"{indent}    {charge:.8f}")
                modified_lines.append(f"{indent}  }}")
                modified_lines.append(f"{indent}}}")
                modified_lines.append(line)
                continue

        modified_lines.append(line)

    return '\n'.join(modified_lines)
