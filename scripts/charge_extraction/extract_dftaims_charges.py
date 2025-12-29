#!/usr/bin/env python3
"""
Extract Mulliken charges from DFT (FHI-aims) calculations for QM9 molecules.
Creates a preprocessed npz file for fast loading.
"""
import numpy as np
from pathlib import Path
from multiprocessing import Pool
import re

num_processes = 36


def parse_dft_mulliken_charges(mulliken_file):
    """
    Parse Mulliken populations from FHI-aims Mulliken.out file.

    The format is:
    - Each atom has a section starting with "Atom number X:"
    - We sum the "occ.number * total" for each state to get electron population
    - Returns the electron population (will be converted to net charge later)
    """
    with open(mulliken_file, 'r') as f:
        content = f.read()

    # Split by atom sections
    atom_sections = re.split(r'Atom number\s+(\d+):', content)

    populations = []

    # Process each atom (skip first empty element)
    for i in range(1, len(atom_sections), 2):
        atom_num = int(atom_sections[i])
        atom_data = atom_sections[i + 1]

        # Find all lines with occupation numbers and totals
        # Format: state eigenvalue occ.number total ...
        lines = atom_data.strip().split('\n')

        total_electrons = 0.0
        for line in lines:
            parts = line.split()
            if len(parts) >= 4:
                try:
                    # Check if this is a data line (starts with number)
                    state_num = int(parts[0])
                    eigenval = float(parts[1])
                    occ_number = float(parts[2])
                    total = float(parts[3])

                    # Sum up electrons: occupation * total population
                    total_electrons += occ_number * total
                except (ValueError, IndexError):
                    continue

        populations.append(total_electrons)

    return np.array(populations)


def parse_geometry_in(geometry_file):
    """
    Parse geometry.in file to extract atomic elements.

    Format:
    atom x y z element
    """
    elements = []
    coordinates = []

    with open(geometry_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('atom'):
                parts = line.split()
                # Format: atom x y z element
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                element = parts[4]
                elements.append(element)
                coordinates.append([x, y, z])

    return elements, np.array(coordinates)


def process_single_molecule(mol_id):
    """Extract data from a single DFT calculation directory"""
    try:
        dft_calc_dir = "/work/home/achmaxim/Research/density_learning/aims/mols/calcs/qm9/calcs_tight"
        calc_dir = Path(dft_calc_dir) / str(mol_id)

        mulliken_file = calc_dir / "Mulliken.out"
        geometry_file = calc_dir / "geometry.in"

        if not mulliken_file.exists() or not geometry_file.exists():
            return None

        # Parse geometry to get elements
        elements, coordinates = parse_geometry_in(geometry_file)

        # Parse Mulliken charges (these are populations, not charges yet)
        populations = parse_dft_mulliken_charges(mulliken_file)

        if len(populations) != len(elements):
            return None

        return {
            'mol_id': mol_id,
            'elements': elements,
            'coordinates': coordinates,
            'populations': populations,
            'n_atoms': len(elements)
        }

    except Exception as e:
        return None


def convert_population_to_charge(populations, elements):
    """
    Convert Mulliken populations to net charges.

    For DFT: charge = Z - population (where Z is total electrons)

    Args:
        populations: array of electron populations
        elements: array of element symbols

    Returns:
        array of net charges
    """
    # DFT uses all electrons
    electron_count = {
        'H': 1,
        'C': 6,
        'N': 7,
        'O': 8,
        'F': 9
    }

    charges = np.zeros(len(populations))
    for i, (pop, elem) in enumerate(zip(populations, elements)):
        charges[i] = electron_count[elem] - pop

    return charges


def main():
    dft_calc_dir = "/work/home/achmaxim/Research/density_learning/aims/mols/calcs/qm9/calcs_tight"

    print("Extracting DFT Mulliken charges from FHI-aims calculations...")

    # Find all calculation directories
    calc_dirs = list(Path(dft_calc_dir).glob("*"))
    # Filter to only numeric directory names (molecule IDs)
    mol_ids = []
    for d in calc_dirs:
        if d.is_dir():
            try:
                mol_id = int(d.name)
                mol_ids.append(mol_id)
            except ValueError:
                continue

    mol_ids.sort()
    total_mols = len(mol_ids)

    print(f"Found {total_mols} molecule directories")
    print(f"Processing in parallel using {num_processes} cores...")

    # Process in parallel
    with Pool(processes=num_processes) as pool:
        results = pool.map(process_single_molecule, mol_ids)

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
    all_populations = []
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
    populations_padded = np.zeros((len(valid_results), max_atoms))
    elements_padded = np.full((len(valid_results), max_atoms), -1, dtype=int)

    for i, result in enumerate(valid_results):
        # Convert populations to charges
        charges = convert_population_to_charge(result['populations'], result['elements'])

        mol_ids.append(result['mol_id'])
        all_elements.append(result['elements'])
        all_coordinates.append(result['coordinates'])
        all_populations.append(result['populations'])
        all_charges.append(charges)
        n_atoms_list.append(result['n_atoms'])

        # Fill padded arrays
        n_atoms = result['n_atoms']
        coords_padded[i, :n_atoms] = result['coordinates']
        charges_padded[i, :n_atoms] = charges
        populations_padded[i, :n_atoms] = result['populations']

        # Convert elements to numbers
        element_nums = [element_to_num[elem] for elem in result['elements']]
        elements_padded[i, :n_atoms] = element_nums

    # Convert lists to arrays
    mol_ids = np.array(mol_ids)
    n_atoms_array = np.array(n_atoms_list)

    # Save to npz file
    output_file = "/home/achmaxim/Research/charge_learning/scripts/charge_extraction/npzs/qm9_dftaims_charges_dataset.npz"

    # Convert variable length arrays to object arrays for storage
    all_elements_obj = np.array(all_elements, dtype=object)
    all_coordinates_obj = np.array(all_coordinates, dtype=object)
    all_charges_obj = np.array(all_charges, dtype=object)
    all_populations_obj = np.array(all_populations, dtype=object)

    np.savez_compressed(output_file,
                       mol_ids=mol_ids,
                       coordinates_padded=coords_padded,
                       charges_padded=charges_padded,
                       populations_padded=populations_padded,
                       elements_padded=elements_padded,
                       n_atoms=n_atoms_array,
                       element_to_num=element_to_num,
                       num_to_element=num_to_element,
                       max_atoms=max_atoms,
                       all_elements=all_elements_obj,
                       all_coordinates=all_coordinates_obj,
                       all_charges=all_charges_obj,
                       all_populations=all_populations_obj)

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
    summary_file = "/home/achmaxim/Research/charge_learning/scripts/charge_extraction/dft_dataset_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("QM9 DFT (FHI-aims) Mulliken Charges Dataset Summary\n")
        f.write("====================================================\n\n")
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
