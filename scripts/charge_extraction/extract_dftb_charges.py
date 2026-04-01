#!/usr/bin/env python3
import numpy as np
from pathlib import Path
from multiprocessing import Pool
import json
import sys
import re

num_processes = 71

def extract_prefix_and_number(name):
    numbers = re.findall(r'\d+', name)
    if numbers:
        last_num = numbers[-1]
        prefix = name.rsplit(last_num, 1)[0]
        return (prefix, int(last_num))
    return (name, 0)

def is_calculation_converged(detailed_out_file):
    if not detailed_out_file.exists():
        return False

    try:
        with open(detailed_out_file, 'r') as f:
            content = f.read()
            return 'SCC converged' in content
    except:
        return False

def process_single_calculation(args):
    calc_dir, base_dir = args
    try:
        calc_dir = Path(calc_dir)
        base_dir = Path(base_dir)
        mol_id = str(calc_dir.relative_to(base_dir))

        detailed_out = calc_dir / "detailed.out"
        if not is_calculation_converged(detailed_out):
            return None

        gen_file = calc_dir / "geometry.gen"
        if not gen_file.exists():
            gen_file = calc_dir / "geo_end.gen"
        if not gen_file.exists():
            gen_file = calc_dir / "geo.gen"
            
        charges_file = calc_dir / "charges.dat"

        if not gen_file.exists() or not charges_file.exists():
            return None

        with open(gen_file, 'r') as f:
            lines = f.readlines()

        first_line_parts = lines[0].split()
        n_atoms = int(first_line_parts[0])
        is_periodic = len(first_line_parts) > 1 and first_line_parts[1].upper() == 'S' # 'S' --> lattice vectors, 'F' --> fractions of lattice vectors (not implemented here)

        atom_types_line = lines[1].strip().split()

        type_to_element = {i+1: element for i, element in enumerate(atom_types_line)}

        elements = []
        coordinates = []

        for i in range(2, 2 + n_atoms):
            parts = lines[i].split()
            atom_idx = int(parts[0])
            type_idx = int(parts[1])
            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])

            elements.append(type_to_element[type_idx])
            coordinates.append([x, y, z])

        lattice_origin = None
        lattice_vectors = None

        if is_periodic and len(lines) >= 2 + n_atoms + 4:
            lattice_origin = [float(x) for x in lines[2 + n_atoms].split()]
            lattice_vectors = []
            for i in range(3):
                lattice_vectors.append([float(x) for x in lines[2 + n_atoms + 1 + i].split()])
            lattice_vectors = np.array(lattice_vectors)

        with open(charges_file, 'r') as f:
            lines = f.readlines()

        # DFTB+ charges.dat format:
        # Line 1: number of atoms
        # Line 2: header info
        # Lines 3+: charge data (first number is the charge, followed by derivatives)
        charges = []

        try:
            # DFTB+ charges.dat format varies:
            # Line 0: number of atoms
            # Line 1: header
            # Lines 2+: charge data (format varies between molecules)

            # Extract all valid charges from data lines
            for line in lines[2:]:  # Skip header lines
                line = line.strip()
                if line and not line.startswith('0 0') and line != '0':
                    try:
                        # Try to parse first number as charge
                        charge = float(line.split()[0])
                        # Skip lines that are essentially zero (derivatives)
                        if abs(charge) > 1e-10:
                            charges.append(charge)
                            if len(charges) == n_atoms:
                                break
                    except (ValueError, IndexError):
                        continue

        except Exception:
            return None

        if len(charges) != n_atoms:
            return None

        result = {
            'mol_id': mol_id,
            'elements': elements,
            'coordinates': np.array(coordinates),
            'charges': np.array(charges),
            'n_atoms': n_atoms,
            'is_periodic': is_periodic
        }

        if is_periodic and lattice_origin is not None and lattice_vectors is not None:
            result['lattice_origin'] = np.array(lattice_origin)
            result['lattice_vectors'] = lattice_vectors

        return result

    except Exception as e:
        return None

def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_dftb_charges.py <config.json>")
        print("\nConfig file should contain:")
        print('  "input_dir": "path/to/calculation/directories"')
        print('  "output_file": "path/to/output.npz"')
        print('  "summary_file": "path/to/summary.txt" (optional)')
        print('  "pattern": "*" (optional, default: "*")')
        return

    config_file = Path(sys.argv[1])
    if not config_file.exists():
        print(f"Error: Config file '{config_file}' does not exist")
        return

    with open(config_file, 'r') as f:
        config = json.load(f)

    input_dir = config.get("input_dir")
    output_file = config.get("output_file")
    summary_file = config.get("summary_file", None)
    pattern = config.get("pattern", "*")

    if not input_dir or not output_file:
        print("Error: Config file must contain 'input_dir' and 'output_file'")
        return

    calc_base_dir = Path(input_dir)
    if not calc_base_dir.exists():
        print(f"Error: Input directory '{calc_base_dir}' does not exist")
        return

    print("Extracting charges and coordinates from all calculations...")

    calc_dirs = [d for d in calc_base_dir.glob(pattern)
                 if d.is_dir() and (d / "charges.dat").exists()]
    total_dirs = len(calc_dirs)

    print(f"Found {total_dirs} calculation directories")
    print(f"Processing in parallel using {num_processes} cores...")

    # Process in parallel
    with Pool(processes=num_processes) as pool:
        results = pool.map(process_single_calculation, [(d, calc_base_dir) for d in calc_dirs])

    # Filter out None results
    valid_results = [r for r in results if r is not None]

    print(f"Successfully processed {len(valid_results)} calculations")

    if not valid_results:
        print("No valid data found!")
        return

    valid_results.sort(key=lambda x: extract_prefix_and_number(x['mol_id']))

    # Prepare data for numpy arrays
    mol_ids = []
    all_elements = []
    all_coordinates = []
    all_charges = []
    n_atoms_list = []
    is_periodic_list = []
    all_lattice_origins = []
    all_lattice_vectors = []

    max_atoms = max(r['n_atoms'] for r in valid_results)
    print(f"Maximum atoms in any molecule: {max_atoms}")

    unique_elements = set()
    for result in valid_results:
        unique_elements.update(result['elements'])

    element_to_num = {elem: i for i, elem in enumerate(sorted(unique_elements))}
    num_to_element = {i: elem for elem, i in element_to_num.items()}

    print(f"Found elements: {sorted(unique_elements)}")

    coords_padded = np.zeros((len(valid_results), max_atoms, 3))
    charges_padded = np.zeros((len(valid_results), max_atoms))
    elements_padded = np.full((len(valid_results), max_atoms), -1, dtype=int)

    for i, result in enumerate(valid_results):
        mol_ids.append(result['mol_id'])
        all_elements.append(result['elements'])
        all_coordinates.append(result['coordinates'])
        all_charges.append(result['charges'])
        n_atoms_list.append(result['n_atoms'])
        is_periodic_list.append(result['is_periodic'])

        if result['is_periodic'] and 'lattice_origin' in result and 'lattice_vectors' in result:
            all_lattice_origins.append(result['lattice_origin'])
            all_lattice_vectors.append(result['lattice_vectors'])
        else:
            all_lattice_origins.append(None)
            all_lattice_vectors.append(None)

        n_atoms = result['n_atoms']
        coords_padded[i, :n_atoms] = result['coordinates']
        charges_padded[i, :n_atoms] = result['charges']

        element_nums = [element_to_num[elem] for elem in result['elements']]
        elements_padded[i, :n_atoms] = element_nums


    mol_ids = np.array(mol_ids, dtype=object)
    n_atoms_array = np.array(n_atoms_list)
    is_periodic_array = np.array(is_periodic_list, dtype=bool)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_elements_obj = np.array(all_elements, dtype=object)
    all_coordinates_obj = np.array(all_coordinates, dtype=object)
    all_charges_obj = np.array(all_charges, dtype=object)
    all_lattice_origins_obj = np.array(all_lattice_origins, dtype=object)
    all_lattice_vectors_obj = np.array(all_lattice_vectors, dtype=object)

    np.savez_compressed(output_path,
                       mol_ids=mol_ids,
                       coordinates_padded=coords_padded,
                       charges_padded=charges_padded,
                       elements_padded=elements_padded,
                       n_atoms=n_atoms_array,
                       element_to_num=element_to_num,
                       num_to_element=num_to_element,
                       max_atoms=max_atoms,
                       all_elements=all_elements_obj,
                       all_coordinates=all_coordinates_obj,
                       all_charges=all_charges_obj,
                       is_periodic=is_periodic_array,
                       all_lattice_origins=all_lattice_origins_obj,
                       all_lattice_vectors=all_lattice_vectors_obj)

    print(f"\nDataset saved to: {output_path}")
    print(f"Dataset statistics:")
    print(f"  Number of molecules: {len(valid_results)}")
    print(f"  Elements found: {len(unique_elements)}")
    print(f"  Max atoms per molecule: {max_atoms}")
    print(f"  Average atoms per molecule: {np.mean(n_atoms_array):.1f}")
    print(f"  Min atoms per molecule: {np.min(n_atoms_array)}")
    print(f"  Max atoms per molecule: {np.max(n_atoms_array)}")

    all_charges_flat = np.concatenate(all_charges)
    print(f"\nCharge statistics: (not net charges, but electrons only!)")
    print(f"  Total charges: {len(all_charges_flat)}")
    print(f"  Mean charge: {np.mean(all_charges_flat):.6f}")
    print(f"  Std charge: {np.std(all_charges_flat):.6f}")
    print(f"  Min charge: {np.min(all_charges_flat):.6f}")
    print(f"  Max charge: {np.max(all_charges_flat):.6f}")

    if summary_file:
        summary_path = Path(summary_file)
    else:
        summary_path = output_path.parent / f"{output_path.stem}_summary.txt"

    summary_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_name = calc_base_dir.name
    with open(summary_path, 'w') as f:
        f.write(f"{dataset_name} DFTB+ Charges Dataset Summary\n")
        f.write(f"{'=' * (len(dataset_name) + 32)}\n\n")
        f.write(f"Number of molecules: {len(valid_results)}\n")
        f.write(f"Elements found: {sorted(unique_elements)}\n")
        f.write(f"Max atoms per molecule: {max_atoms}\n")
        f.write(f"Average atoms per molecule: {np.mean(n_atoms_array):.1f}\n")
        f.write(f"Min atoms per molecule: {np.min(n_atoms_array)}\n")
        f.write(f"Max atoms per molecule: {np.max(n_atoms_array)}\n")
        f.write(f"\nCharge statistics:\n")
        f.write(f"  Total charges: {len(all_charges_flat)}\n")
        f.write(f"  Mean charge: {np.mean(all_charges_flat):.6f}\n")
        f.write(f"  Std charge: {np.std(all_charges_flat):.6f}\n")
        f.write(f"  Min charge: {np.min(all_charges_flat):.6f}\n")
        f.write(f"  Max charge: {np.max(all_charges_flat):.6f}\n")
        f.write(f"\nElement mapping:\n")
        for elem, num in sorted(element_to_num.items()):
            f.write(f"  {elem}: {num}\n")

    print(f"Summary saved to: {summary_path}")

    print(f"\nTo load the dataset in Python:")
    print(f"import numpy as np")
    print(f"data = np.load('{output_path}', allow_pickle=True)")
    print(f"coords = data['coordinates_padded']")
    print(f"charges = data['charges_padded']")
    print(f"elements = data['elements_padded']")
    print(f"n_atoms = data['n_atoms']")

if __name__ == "__main__":
    main()

    # data_dict = process_single_calculation("/home/achmaxim/Research/charge_learning/data/cuzno/dftb_vdw_cuzno_quasinano/scf_zno_cu_transitions_qe_9/")
    # # print(list(data_dict.keys()))
    # for key, value in data_dict.items():
    #     print(key, "\n", value, np.shape(value), "\n")