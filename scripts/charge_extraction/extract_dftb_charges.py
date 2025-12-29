#!/usr/bin/env python3
import numpy as np
from pathlib import Path
from multiprocessing import Pool
import re

num_processes = 72

def process_single_calculation(calc_dir):
    """Extract data from a single calculation directory"""
    try:
        calc_dir = Path(calc_dir)
        mol_id = int(calc_dir.name.replace('calc_', ''))

        # Read geometry file for coordinates and elements
        gen_file = calc_dir / "geometry.gen"
        charges_file = calc_dir / "charges.dat"

        if not gen_file.exists() or not charges_file.exists():
            return None

        # Parse geometry file
        with open(gen_file, 'r') as f:
            lines = f.readlines()

        n_atoms = int(lines[0].split()[0])
        atom_types_line = lines[1].strip().split()

        # Create mapping from type number to element symbol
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

        # Parse charges file - DFTB+ format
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

        return {
            'mol_id': mol_id,
            'elements': elements,
            'coordinates': np.array(coordinates),
            'charges': np.array(charges),
            'n_atoms': n_atoms
        }

    except Exception as e:
        return None

def main():
    calc_base_dir = "/home/achmaxim/Research/charge_learning/data/qm9/calcs_PTBP"

    print("Extracting charges and coordinates from all calculations...")

    # Find all calculation directories
    calc_dirs = list(Path(calc_base_dir).glob("calc_*"))
    total_dirs = len(calc_dirs)

    print(f"Found {total_dirs} calculation directories")
    print(f"Processing in parallel using {num_processes} cores...")

    # Process in parallel
    with Pool(processes=num_processes) as pool:
        results = pool.map(process_single_calculation, calc_dirs)

    # Filter out None results
    valid_results = [r for r in results if r is not None]

    print(f"Successfully processed {len(valid_results)} calculations")

    if not valid_results:
        print("No valid data found!")
        return

    # Sort by molecule ID
    valid_results.sort(key=lambda x: x['mol_id'])

    # Prepare data for numpy arrays
    mol_ids = []
    all_elements = []
    all_coordinates = []
    all_charges = []
    n_atoms_list = []

    # Also create padded arrays for easier ML processing
    max_atoms = max(r['n_atoms'] for r in valid_results)
    print(f"Maximum atoms in any molecule: {max_atoms}")

    # Create element to number mapping
    unique_elements = set()
    for result in valid_results:
        unique_elements.update(result['elements'])

    element_to_num = {elem: i for i, elem in enumerate(sorted(unique_elements))}
    num_to_element = {i: elem for elem, i in element_to_num.items()}

    print(f"Found elements: {sorted(unique_elements)}")

    # Padded arrays (padded with zeros, -1 for missing atoms)
    coords_padded = np.zeros((len(valid_results), max_atoms, 3))
    charges_padded = np.zeros((len(valid_results), max_atoms))
    elements_padded = np.full((len(valid_results), max_atoms), -1, dtype=int)

    for i, result in enumerate(valid_results):
        mol_ids.append(result['mol_id'])
        all_elements.append(result['elements'])
        all_coordinates.append(result['coordinates'])
        all_charges.append(result['charges'])
        n_atoms_list.append(result['n_atoms'])

        # Fill padded arrays
        n_atoms = result['n_atoms']
        coords_padded[i, :n_atoms] = result['coordinates']
        charges_padded[i, :n_atoms] = result['charges']

        # Convert elements to numbers
        element_nums = [element_to_num[elem] for elem in result['elements']]
        elements_padded[i, :n_atoms] = element_nums


    # Convert lists to arrays
    mol_ids = np.array(mol_ids)
    n_atoms_array = np.array(n_atoms_list)

    # Save to npz file
    output_file = "/home/achmaxim/Research/charge_learning/scripts/charge_extraction/npzs/qm9_charges_dft.npz"

    # Convert variable length arrays to object arrays for storage
    all_elements_obj = np.array(all_elements, dtype=object)
    all_coordinates_obj = np.array(all_coordinates, dtype=object)
    all_charges_obj = np.array(all_charges, dtype=object)

    np.savez_compressed(output_file,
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
                       all_charges=all_charges_obj)

    print(f"\nDataset saved to: {output_file}")
    print(f"Dataset statistics:")
    print(f"  Number of molecules: {len(valid_results)}")
    print(f"  Elements found: {len(unique_elements)}")
    print(f"  Max atoms per molecule: {max_atoms}")
    print(f"  Average atoms per molecule: {np.mean(n_atoms_array):.1f}")
    print(f"  Min atoms per molecule: {np.min(n_atoms_array)}")
    print(f"  Max atoms per molecule: {np.max(n_atoms_array)}")

    # Print charge statistics
    all_charges_flat = np.concatenate(all_charges)
    print(f"\nCharge statistics:")
    print(f"  Total charges: {len(all_charges_flat)}")
    print(f"  Mean charge: {np.mean(all_charges_flat):.6f}")
    print(f"  Std charge: {np.std(all_charges_flat):.6f}")
    print(f"  Min charge: {np.min(all_charges_flat):.6f}")
    print(f"  Max charge: {np.max(all_charges_flat):.6f}")

    # Save a summary file
    summary_file = "/home/achmaxim/Research/charge_learning/scripts/charge_extraction/dataset_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("QM9 DFTB+ Charges Dataset Summary\n")
        f.write("================================\n\n")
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

    print(f"Summary saved to: {summary_file}")

    print(f"\nTo load the dataset in Python:")
    print(f"import numpy as np")
    print(f"data = np.load('{output_file}', allow_pickle=True)")
    print(f"coords = data['coordinates_padded']")
    print(f"charges = data['charges_padded']")
    print(f"elements = data['elements_padded']")
    print(f"n_atoms = data['n_atoms']")

if __name__ == "__main__":
    main()