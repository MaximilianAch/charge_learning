#!/usr/bin/env python3
"""
Utility functions for element-specific charge prediction models.

This module provides functions to filter molecular data by element type,
enabling training of separate models for each element (H, C, N, O).
"""
import numpy as np
from ase import Atoms

def filter_atoms_by_element(coordinates, elements, charges, n_atoms, target_element):
    """
    Filter molecular data to include only atoms of the specified element.

    Args:
        coordinates: List of coordinate arrays for each molecule
        elements: List of element arrays for each molecule
        charges: List of charge arrays for each molecule
        n_atoms: Array of number of atoms per molecule
        target_element: Element symbol to filter for (e.g., 'H', 'C', 'N', 'O')

    Returns:
        Dictionary with filtered data containing only target element atoms
    """
    filtered_coords = []
    filtered_elements = []
    filtered_charges = []
    filtered_n_atoms = []

    total_atoms_original = 0
    total_atoms_filtered = 0
    molecules_with_element = 0

    for mol_coords, mol_elements, mol_charges, n_atom in zip(coordinates, elements, charges, n_atoms):
        # Get valid atoms for this molecule
        valid_coords = mol_coords[:n_atom]
        valid_elements = mol_elements[:n_atom]
        valid_charges = mol_charges[:n_atom]

        total_atoms_original += n_atom

        # Find indices of target element
        element_mask = np.array(valid_elements) == target_element
        element_indices = np.where(element_mask)[0]

        if len(element_indices) > 0:
            # This molecule contains the target element
            molecules_with_element += 1

            # Extract only target element atoms
            element_coords = valid_coords[element_indices]
            element_elements = valid_elements[element_indices]
            element_charges = valid_charges[element_indices]

            filtered_coords.append(element_coords)
            filtered_elements.append(element_elements)
            filtered_charges.append(element_charges)
            filtered_n_atoms.append(len(element_indices))

            total_atoms_filtered += len(element_indices)

    print(f"Element filtering results for {target_element}:")
    print(f"  Molecules with {target_element}: {molecules_with_element}/{len(coordinates)} ({100*molecules_with_element/len(coordinates):.1f}%)")
    print(f"  Total {target_element} atoms: {total_atoms_filtered}/{total_atoms_original} ({100*total_atoms_filtered/total_atoms_original:.1f}%)")

    return {
        'coordinates': filtered_coords,
        'elements': filtered_elements,
        'charges': filtered_charges,
        'n_atoms': np.array(filtered_n_atoms),
        'stats': {
            'molecules_with_element': molecules_with_element,
            'total_molecules': len(coordinates),
            'total_atoms_filtered': total_atoms_filtered,
            'total_atoms_original': total_atoms_original
        }
    }

def filter_molecular_data_by_element(molecular_coords, molecular_elements, molecular_charges, molecular_n_atoms, target_element):
    """
    Filter entire molecular dataset to keep only molecules containing the target element,
    but preserve the full molecular context (all atoms in each molecule).

    This is useful when you want to train on molecules that contain the target element
    but still need the full molecular environment for SOAP descriptors.

    Args:
        molecular_coords: List of coordinate arrays for each molecule
        molecular_elements: List of element arrays for each molecule
        molecular_charges: List of charge arrays for each molecule
        molecular_n_atoms: Array of number of atoms per molecule
        target_element: Element symbol to filter for (e.g., 'H', 'C', 'N', 'O')

    Returns:
        Dictionary with filtered molecular data containing only molecules with target element
    """
    filtered_mol_coords = []
    filtered_mol_elements = []
    filtered_mol_charges = []
    filtered_mol_n_atoms = []

    molecules_with_element = 0

    for mol_coords, mol_elements, mol_charges, n_atom in zip(molecular_coords, molecular_elements, molecular_charges, molecular_n_atoms):
        # Check if this molecule contains the target element
        valid_elements = mol_elements[:n_atom]
        has_target_element = target_element in valid_elements

        if has_target_element:
            molecules_with_element += 1
            filtered_mol_coords.append(mol_coords)
            filtered_mol_elements.append(mol_elements)
            filtered_mol_charges.append(mol_charges)
            filtered_mol_n_atoms.append(n_atom)

    print(f"Molecular filtering results for {target_element}:")
    print(f"  Molecules containing {target_element}: {molecules_with_element}/{len(molecular_coords)} ({100*molecules_with_element/len(molecular_coords):.1f}%)")

    return {
        'coordinates': filtered_mol_coords,
        'elements': filtered_mol_elements,
        'charges': filtered_mol_charges,
        'n_atoms': np.array(filtered_mol_n_atoms),
        'stats': {
            'molecules_with_element': molecules_with_element,
            'total_molecules': len(molecular_coords)
        }
    }

def convert_to_ase_atoms_element_specific(coords, elements, target_element):
    """
    Convert coordinates and elements to ASE Atoms objects, optimized for element-specific training.

    Args:
        coords: List of coordinate arrays
        elements: List of element arrays
        target_element: Target element for this model

    Returns:
        List of ASE Atoms objects
    """
    atoms_list = []
    element_to_atomic_number = {'C': 6, 'F': 9, 'H': 1, 'N': 7, 'O': 8, 'Ni': 28, 'Cu': 29, 'Zn': 30}

    for coord, elem in zip(coords, elements):
        # Convert element symbols to atomic numbers (nuclear charges)
        atomic_numbers = [element_to_atomic_number[e] for e in elem]
        atoms = Atoms(numbers=atomic_numbers, positions=coord)
        atoms_list.append(atoms)

    return atoms_list

def get_element_statistics(coordinates, elements, charges, n_atoms):
    """
    Get statistics about element distribution in the dataset.

    Args:
        coordinates: List of coordinate arrays
        elements: List of element arrays
        charges: List of charge arrays
        n_atoms: Array of number of atoms per molecule

    Returns:
        Dictionary with element statistics
    """
    all_unique_elements = set()
    for mol_elements, n_atom in zip(elements, n_atoms):
        all_unique_elements.update(mol_elements[:n_atom])

    element_counts = {elem: 0 for elem in all_unique_elements}
    molecules_with_element = {elem: 0 for elem in all_unique_elements}
    element_charges = {elem: [] for elem in all_unique_elements}

    total_atoms = 0

    for mol_elements, mol_charges, n_atom in zip(elements, charges, n_atoms):
        valid_elements = mol_elements[:n_atom]
        valid_charges = mol_charges[:n_atom]
        total_atoms += n_atom

        elements_in_molecule = set(valid_elements)

        for element in element_counts.keys():
            if element in elements_in_molecule:
                molecules_with_element[element] += 1

        for elem, charge in zip(valid_elements, valid_charges):
            if elem in element_counts:
                element_counts[elem] += 1
                element_charges[elem].append(charge)

    # Calculate statistics
    stats = {
        'total_molecules': len(coordinates),
        'total_atoms': total_atoms,
        'element_counts': element_counts,
        'molecules_with_element': molecules_with_element,
        'element_percentages': {elem: 100 * count / total_atoms for elem, count in element_counts.items()},
        'molecule_percentages': {elem: 100 * count / len(coordinates) for elem, count in molecules_with_element.items()},
        'charge_statistics': {}
    }

    # Calculate charge statistics for each element
    for elem, charges_list in element_charges.items():
        if charges_list:
            charges_array = np.array(charges_list)
            stats['charge_statistics'][elem] = {
                'mean': np.mean(charges_array),
                'std': np.std(charges_array),
                'min': np.min(charges_array),
                'max': np.max(charges_array)
            }

    return stats

def print_element_statistics(stats):
    """Print formatted element statistics."""
    print("Dataset Element Statistics:")
    print("=" * 50)
    print(f"Total molecules: {stats['total_molecules']}")
    print(f"Total atoms: {stats['total_atoms']}")
    print()

    print("Element distribution:")
    sorted_elements = sorted(stats['element_counts'].keys())
    for elem in sorted_elements:
        count = stats['element_counts'][elem]
        pct = stats['element_percentages'][elem]
        mol_count = stats['molecules_with_element'][elem]
        mol_pct = stats['molecule_percentages'][elem]
        print(f"  {elem}: {count:6d} atoms ({pct:5.1f}%) in {mol_count:6d} molecules ({mol_pct:5.1f}%)")

    print()
    print("Charge statistics by element:")
    for elem in sorted_elements:
        if elem in stats['charge_statistics']:
            charge_stats = stats['charge_statistics'][elem]
            print(f"  {elem}: mean={charge_stats['mean']:6.3f}, std={charge_stats['std']:6.3f}, range=[{charge_stats['min']:6.3f}, {charge_stats['max']:6.3f}]")