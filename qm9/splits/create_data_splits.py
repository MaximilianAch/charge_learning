#!/usr/bin/env python3
import numpy as np
import pickle
from pathlib import Path

def create_qm9_splits(train_size=100000, val_size=10000, test_size=10000, random_seed=42, exclude_fluorine=True):
    """
    Create train/validation/test splits for QM9 dataset

    Args:
        train_size: Number of molecules for training (default: 100k)
        val_size: Number of molecules for validation (default: 10k)
        test_size: Number of molecules for testing (default: 10k)
        random_seed: Random seed for reproducibility
        exclude_fluorine: Whether to exclude molecules containing fluorine (default: True)
    """
    # Load the dataset
    data_file = "/home/achmaxim/Research/charge_learning/qm9/data_processing/qm9_charges_dataset.npz"
    print(f"Loading dataset from {data_file}...")

    data = np.load(data_file, allow_pickle=True)
    mol_ids = data['mol_ids']
    all_elements = data['all_elements']
    total_molecules = len(mol_ids)

    print(f"Total molecules available: {total_molecules}")

    # Filter out fluorine-containing molecules if requested
    if exclude_fluorine:
        print("Filtering out molecules containing fluorine...")
        non_fluorine_mask = np.array([('F' not in mol_elements) for mol_elements in all_elements])
        valid_indices = np.where(non_fluorine_mask)[0]
        fluorine_count = total_molecules - len(valid_indices)

        print(f"Molecules with fluorine: {fluorine_count}")
        print(f"Molecules without fluorine: {len(valid_indices)}")

        # Update to work with non-fluorine molecules only
        mol_ids = mol_ids[valid_indices]
        total_available = len(valid_indices)
    else:
        valid_indices = np.arange(total_molecules)
        total_available = total_molecules

    print(f"Available molecules for splitting: {total_available}")
    print(f"Requested split sizes: train={train_size}, val={val_size}, test={test_size}")

    total_requested = train_size + val_size + test_size
    if total_requested > total_available:
        raise ValueError(f"Requested total size ({total_requested}) exceeds available molecules ({total_available})")

    # Set random seed for reproducibility
    np.random.seed(random_seed)

    # Create random permutation of available molecule indices
    perm_indices = np.random.permutation(total_available)

    # Split the permuted indices
    train_perm = perm_indices[:train_size]
    val_perm = perm_indices[train_size:train_size + val_size]
    test_perm = perm_indices[train_size + val_size:train_size + val_size + test_size]

    # Map back to original dataset indices
    train_indices = valid_indices[train_perm]
    val_indices = valid_indices[val_perm]
    test_indices = valid_indices[test_perm]

    # Get corresponding molecule IDs from original dataset
    original_mol_ids = data['mol_ids']  # Use original mol_ids
    train_mol_ids = original_mol_ids[train_indices]
    val_mol_ids = original_mol_ids[val_indices]
    test_mol_ids = original_mol_ids[test_indices]

    # Create splits dictionary
    splits = {
        'train': {
            'indices': train_indices,
            'mol_ids': train_mol_ids,
            'size': len(train_indices)
        },
        'val': {
            'indices': val_indices,
            'mol_ids': val_mol_ids,
            'size': len(val_indices)
        },
        'test': {
            'indices': test_indices,
            'mol_ids': test_mol_ids,
            'size': len(test_indices)
        }
    }

    # Add metadata
    splits['metadata'] = {
        'total_molecules': total_molecules,
        'available_molecules': total_available,
        'exclude_fluorine': exclude_fluorine,
        'fluorine_molecules_excluded': total_molecules - total_available if exclude_fluorine else 0,
        'random_seed': random_seed,
        'split_sizes': {
            'train': train_size,
            'val': val_size,
            'test': test_size
        }
    }

    # Save splits
    split_name = f"{train_size//1000}k_{val_size//1000}k_{test_size//1000}k"
    if exclude_fluorine:
        split_name += "_no_F"
    splits_dir = Path(f"/home/achmaxim/Research/charge_learning/qm9/splits/{split_name}")
    splits_dir.mkdir(exist_ok=True)

    # Save as pickle file (preserves exact numpy arrays)
    pickle_file = splits_dir / "qm9_splits.pkl"
    with open(pickle_file, 'wb') as f:
        pickle.dump(splits, f)

    # Save as npz file (more portable)
    npz_file = splits_dir / "qm9_splits.npz"
    np.savez_compressed(npz_file,
                       train_indices=train_indices,
                       val_indices=val_indices,
                       test_indices=test_indices,
                       train_mol_ids=train_mol_ids,
                       val_mol_ids=val_mol_ids,
                       test_mol_ids=test_mol_ids,
                       total_molecules=total_molecules,
                       random_seed=random_seed)

    # Save human-readable summary
    summary_file = splits_dir / "splits_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("QM9 Dataset Splits Summary\n")
        f.write("=========================\n\n")
        f.write(f"Total molecules in dataset: {total_molecules}\n")
        if exclude_fluorine:
            f.write(f"Molecules with fluorine (excluded): {total_molecules - total_available}\n")
            f.write(f"Molecules without fluorine: {total_available}\n")
        f.write(f"Available molecules for splitting: {total_available}\n")
        f.write(f"Random seed used: {random_seed}\n")
        f.write(f"Exclude fluorine: {exclude_fluorine}\n\n")
        f.write("Split sizes:\n")
        f.write(f"  Training:   {len(train_indices):6d} molecules ({len(train_indices)/total_available*100:.1f}%)\n")
        f.write(f"  Validation: {len(val_indices):6d} molecules ({len(val_indices)/total_available*100:.1f}%)\n")
        f.write(f"  Test:       {len(test_indices):6d} molecules ({len(test_indices)/total_available*100:.1f}%)\n")
        f.write(f"  Used:       {total_requested:6d} molecules ({total_requested/total_available*100:.1f}%)\n")
        f.write(f"  Unused:     {total_available-total_requested:6d} molecules ({(total_available-total_requested)/total_available*100:.1f}%)\n\n")

        f.write("Molecule ID ranges:\n")
        f.write(f"  Training:   {np.min(train_mol_ids)} - {np.max(train_mol_ids)}\n")
        f.write(f"  Validation: {np.min(val_mol_ids)} - {np.max(val_mol_ids)}\n")
        f.write(f"  Test:       {np.min(test_mol_ids)} - {np.max(test_mol_ids)}\n\n")

        f.write("Files created:\n")
        f.write(f"  {pickle_file} (Python pickle format)\n")
        f.write(f"  {npz_file} (NumPy compressed format)\n")
        f.write(f"  {summary_file} (this summary)\n")

    print(f"\nSplits created successfully!")
    print(f"Training set:   {len(train_indices):6d} molecules")
    print(f"Validation set: {len(val_indices):6d} molecules")
    print(f"Test set:       {len(test_indices):6d} molecules")
    print(f"Total used:     {total_requested:6d} molecules ({total_requested/total_available*100:.1f}%)")
    print(f"\nFiles saved:")
    print(f"  {pickle_file}")
    print(f"  {npz_file}")
    print(f"  {summary_file}")

    return splits

def load_splits(format='pkl', split_name='100k_10k_10k'):
    """
    Load the created splits

    Args:
        format: 'pkl' for pickle format or 'npz' for numpy format
        split_name: Name of the split directory (e.g., '100k_10k_10k')
    """
    splits_dir = Path(f"/home/achmaxim/Research/charge_learning/qm9/splits/{split_name}")

    if format == 'pkl':
        splits_file = splits_dir / "qm9_splits.pkl"
        with open(splits_file, 'rb') as f:
            return pickle.load(f)
    elif format == 'npz':
        splits_file = splits_dir / "qm9_splits.npz"
        return np.load(splits_file)
    else:
        raise ValueError("format must be 'pkl' or 'npz'")

def get_split_data(split_name, data_file="/home/achmaxim/Research/charge_learning/qm9/data_processing/qm9_charges_dataset.npz", split_dir='100k_10k_10k'):
    """
    Get the actual data arrays for a specific split

    Args:
        split_name: 'train', 'val', or 'test'
        data_file: Path to the main dataset file
        split_dir: Name of the split directory (e.g., '100k_10k_10k')

    Returns:
        Dictionary with split data arrays
    """
    # Load splits
    splits = load_splits('pkl', split_dir)
    indices = splits[split_name]['indices']

    # Load main dataset
    data = np.load(data_file, allow_pickle=True)

    # Extract split data
    split_data = {
        'mol_ids': data['mol_ids'][indices],
        'coordinates_padded': data['coordinates_padded'][indices],
        'charges_padded': data['charges_padded'][indices],
        'elements_padded': data['elements_padded'][indices],
        'n_atoms': data['n_atoms'][indices],
        'indices': indices
    }

    # Also include variable-length arrays if available
    if 'all_coordinates' in data:
        all_coords = data['all_coordinates']
        all_charges = data['all_charges']
        all_elements = data['all_elements']

        split_data['all_coordinates'] = all_coords[indices]
        split_data['all_charges'] = all_charges[indices]
        split_data['all_elements'] = all_elements[indices]

    return split_data

if __name__ == "__main__":
    # Create the splits (excluding fluorine by default)
    splits = create_qm9_splits(train_size=100000, val_size=10000, test_size=10000, random_seed=42, exclude_fluorine=True)

    print("\n" + "="*50)
    print("Example usage:")
    print("="*50)
    print("\n# Load splits:")
    print("splits = load_splits('pkl')")
    print("train_indices = splits['train']['indices']")
    print("\n# Get actual data for training:")
    print("train_data = get_split_data('train')")
    print("train_coords = train_data['coordinates_padded']")
    print("train_charges = train_data['charges_padded']")