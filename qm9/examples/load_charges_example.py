#!/usr/bin/env python3
import numpy as np

# Load the dataset
print("Loading dataset...")
data = np.load('/home/achmaxim/Research/charge_learning/qm9/data_processing/qm9_charges_dataset.npz', allow_pickle=True)

print(f"Dataset contains {len(data['mol_ids'])} molecules")

# Example 1: Load first molecule (index 0)
print("\n=== Load first molecule ===")
mol_index = 0
mol_id = data['mol_ids'][mol_index]
elements = data['all_elements'][mol_index]
coordinates = data['all_coordinates'][mol_index]
charges = data['all_charges'][mol_index]
n_atoms = data['n_atoms'][mol_index]

print(f"Molecule ID: {mol_id}")
print(f"Number of atoms: {n_atoms}")
print(f"Elements: {list(elements)}")
print(f"Coordinates shape: {coordinates.shape}")
print(f"Charges: {charges}")

# Example 2: Find molecule by ID
mol_idx = 4512
print(f"\n=== Find molecule {mol_idx} ===")
mol_ids = data['mol_ids']
idx_ = np.where(mol_ids == mol_idx)[0]
if len(idx_) > 0:
    idx = idx_[0]
    mol_id = data['mol_ids'][idx]
    elements = data['all_elements'][idx]
    coordinates = data['all_coordinates'][idx]
    charges = data['all_charges'][idx]

    print(f"Found at index: {idx}")
    print(f"Elements: {list(elements)}")
    print(f"Charges: {charges}")
    print(f"Total charge: {np.sum(charges):.6f}")
else:
    print(f"Molecule {mol_idx} not found")

print("\n=== Quick usage summary ===")
print("To load any molecule without padding:")
print("data = np.load('../data_processing/qm9_charges_dataset.npz', allow_pickle=True)")
print("mol_index = 0  # or any index 0-133884")
print("elements = data['all_elements'][mol_index]")
print("coords = data['all_coordinates'][mol_index]")
print("charges = data['all_charges'][mol_index]")
print("mol_id = data['mol_ids'][mol_index]")