#!/usr/bin/env python3
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split

def create_dataset_splits(
    data_path: str,
    output_dir: str,
    train_size: int,
    val_size: int,
    test_size: int,
    random_seed: int = 42,
    exclude_elements: Optional[List[str]] = None,
    min_species: Optional[int] = None,
    split_name: Optional[str] = None
) -> Dict:
    data = np.load(data_path, allow_pickle=True)

    if 'mol_ids' not in data:
        raise ValueError(f"Dataset {data_path} must contain 'mol_ids' field")

    mol_ids = data['mol_ids']
    all_elements = data['all_elements']
    total_molecules = len(mol_ids)

    print(f"Loading dataset from {data_path}...")
    print(f"Total molecules available: {total_molecules}")

    filter_mask = np.ones(total_molecules, dtype=bool)

    if exclude_elements:
        print(f"Filtering out molecules containing: {exclude_elements}")
        exclusion_mask = np.array([
            not any(elem in mol_elements for elem in exclude_elements)
            for mol_elements in all_elements
        ])
        filter_mask &= exclusion_mask
        excluded_by_element = total_molecules - np.sum(exclusion_mask)
        print(f"Molecules excluded by element: {excluded_by_element}")

    if min_species is not None:
        print(f"Filtering molecules with fewer than {min_species} species")
        species_mask = np.array([
            len(set(mol_elements)) >= min_species
            for mol_elements in all_elements
        ])
        filter_mask &= species_mask
        excluded_by_species = total_molecules - np.sum(species_mask)
        print(f"Molecules excluded by min_species: {excluded_by_species}")

    valid_indices = np.where(filter_mask)[0]
    total_excluded = total_molecules - len(valid_indices)

    if exclude_elements or min_species is not None:
        print(f"Total molecules excluded: {total_excluded}")
        print(f"Molecules retained: {len(valid_indices)}")

    mol_ids = mol_ids[valid_indices]
    total_available = len(valid_indices)

    print(f"Available molecules for splitting: {total_available}")
    print(f"Requested split sizes: train={train_size}, val={val_size}, test={test_size}")

    total_requested = train_size + val_size + test_size
    if total_requested > total_available:
        raise ValueError(f"Requested total size ({total_requested}) exceeds available molecules ({total_available})")

    np.random.seed(random_seed)
    perm_indices = np.random.permutation(total_available)

    train_perm = perm_indices[:train_size]
    val_perm = perm_indices[train_size:train_size + val_size]
    test_perm = perm_indices[train_size + val_size:train_size + val_size + test_size]

    train_indices = valid_indices[train_perm]
    val_indices = valid_indices[val_perm]
    test_indices = valid_indices[test_perm]

    original_mol_ids = data['mol_ids']
    train_mol_ids = original_mol_ids[train_indices]
    val_mol_ids = original_mol_ids[val_indices]
    test_mol_ids = original_mol_ids[test_indices]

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

    splits['metadata'] = {
        'total_molecules': total_molecules,
        'available_molecules': total_available,
        'exclude_elements': exclude_elements if exclude_elements else [],
        'min_species': min_species,
        'molecules_excluded': total_molecules - total_available,
        'random_seed': random_seed,
        'split_sizes': {
            'train': train_size,
            'val': val_size,
            'test': test_size
        }
    }

    if split_name is None:
        split_name = f"{train_size}_{val_size}_{test_size}"
        if exclude_elements:
            exclude_str = "_no_" + "_".join(exclude_elements)
            split_name += exclude_str
        if min_species is not None:
            split_name += f"_minsp{min_species}"

    splits_dir = Path(output_dir) / split_name
    splits_dir.mkdir(parents=True, exist_ok=True)

    pickle_file = splits_dir / "splits.pkl"
    with open(pickle_file, 'wb') as f:
        pickle.dump(splits, f)

    npz_file = splits_dir / "splits.npz"
    np.savez_compressed(npz_file,
                       train_indices=train_indices,
                       val_indices=val_indices,
                       test_indices=test_indices,
                       train_mol_ids=train_mol_ids,
                       val_mol_ids=val_mol_ids,
                       test_mol_ids=test_mol_ids,
                       total_molecules=total_molecules,
                       random_seed=random_seed)

    summary_file = splits_dir / "splits_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("Dataset Splits Summary\n")
        f.write("======================\n\n")
        f.write(f"Dataset: {Path(data_path).name}\n")
        f.write(f"Total molecules in dataset: {total_molecules}\n")
        if exclude_elements or min_species is not None:
            if exclude_elements:
                f.write(f"Excluded elements: {exclude_elements}\n")
            if min_species is not None:
                f.write(f"Minimum species required: {min_species}\n")
            f.write(f"Molecules excluded by filters: {total_molecules - total_available}\n")
            f.write(f"Molecules retained: {total_available}\n")
        f.write(f"Available molecules for splitting: {total_available}\n")
        f.write(f"Random seed used: {random_seed}\n\n")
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
        f.write(f"  {pickle_file.name} (Python pickle format)\n")
        f.write(f"  {npz_file.name} (NumPy compressed format)\n")
        f.write(f"  {summary_file.name} (this summary)\n")

    print(f"\nSplits created successfully!")
    print(f"Training set:   {len(train_indices):6d} molecules")
    print(f"Validation set: {len(val_indices):6d} molecules")
    print(f"Test set:       {len(test_indices):6d} molecules")
    print(f"Total used:     {total_requested:6d} molecules ({total_requested/total_available*100:.1f}%)")
    print(f"\nFiles saved to: {splits_dir}")

    return splits

def load_splits(splits_path: str) -> Dict:
    splits_dir = Path(splits_path)

    pickle_file = splits_dir / "splits.pkl"
    if pickle_file.exists():
        with open(pickle_file, 'rb') as f:
            return pickle.load(f)

    pickle_file_qm9 = splits_dir / "qm9_splits.pkl"
    if pickle_file_qm9.exists():
        with open(pickle_file_qm9, 'rb') as f:
            return pickle.load(f)

    raise FileNotFoundError(f"No splits file found in {splits_path}")

def get_split_data(data_path: str, splits_path: str, split_name: str) -> Dict:
    splits = load_splits(splits_path)

    data = np.load(data_path, allow_pickle=True)

    indices = splits[split_name]['indices']

    split_data = {
        'mol_ids': data['mol_ids'][indices],
        'n_atoms': data['n_atoms'][indices],
        'indices': indices
    }

    if 'coordinates_padded' in data:
        split_data['coordinates_padded'] = data['coordinates_padded'][indices]
        split_data['charges_padded'] = data['charges_padded'][indices]
        split_data['elements_padded'] = data['elements_padded'][indices]

    if 'all_coordinates' in data:
        split_data['all_coordinates'] = data['all_coordinates'][indices]
        split_data['all_charges'] = data['all_charges'][indices]
        split_data['all_elements'] = data['all_elements'][indices]

    if 'is_periodic' in data:
        split_data['is_periodic'] = data['is_periodic'][indices]

    if 'all_lattice_origins' in data:
        split_data['all_lattice_origins'] = data['all_lattice_origins'][indices]

    if 'all_lattice_vectors' in data:
        split_data['all_lattice_vectors'] = data['all_lattice_vectors'][indices]

    return split_data

def create_cv_splits(
    data_path: str,
    output_dir: str,
    n_splits: int = 3,
    test_ratio: float = 0.20,
    random_seed: int = 42,
    exclude_elements: Optional[List[str]] = None,
    min_species: Optional[int] = None,
    split_name: Optional[str] = None
) -> List[Dict]:
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits}")

    data = np.load(data_path, allow_pickle=True)

    if 'mol_ids' not in data:
        raise ValueError(f"Dataset {data_path} must contain 'mol_ids' field")

    mol_ids = data['mol_ids']
    all_elements = data['all_elements']
    total_molecules = len(mol_ids)

    print(f"Loading dataset from {data_path}...")
    print(f"Total molecules available: {total_molecules}")

    filter_mask = np.ones(total_molecules, dtype=bool)

    if exclude_elements:
        print(f"Filtering out molecules containing: {exclude_elements}")
        exclusion_mask = np.array([
            not any(elem in mol_elements for elem in exclude_elements)
            for mol_elements in all_elements
        ])
        filter_mask &= exclusion_mask
        excluded_by_element = total_molecules - np.sum(exclusion_mask)
        print(f"Molecules excluded by element: {excluded_by_element}")

    if min_species is not None:
        print(f"Filtering molecules with fewer than {min_species} species")
        species_mask = np.array([
            len(set(mol_elements)) >= min_species
            for mol_elements in all_elements
        ])
        filter_mask &= species_mask
        excluded_by_species = total_molecules - np.sum(species_mask)
        print(f"Molecules excluded by min_species: {excluded_by_species}")

    valid_indices = np.where(filter_mask)[0]
    total_excluded = total_molecules - len(valid_indices)
    total_available = len(valid_indices)

    if exclude_elements or min_species is not None:
        print(f"Total molecules excluded: {total_excluded}")
        print(f"Molecules retained: {total_available}")

    if n_splits > total_available:
        raise ValueError(f"n_splits ({n_splits}) exceeds available molecules ({total_available})")

    perm = np.random.default_rng(random_seed).permutation(total_available)
    n_test = int(total_available * test_ratio)
    test_perm = perm[:n_test]
    pool_perm = perm[n_test:]

    folds = np.array_split(pool_perm, n_splits)
    fold_size = len(folds[0])
    n_train = len(pool_perm) - fold_size

    print(f"\nCV splits: n_splits={n_splits}, test={n_test}, val≈{fold_size}, train≈{n_train} per split")

    if split_name is None:
        split_name = f"cv{n_splits}splits_seed{random_seed}"
        if exclude_elements:
            split_name += "_no_" + "_".join(exclude_elements)
        if min_species is not None:
            split_name += f"_minsp{min_species}"

    cv_dir = Path(output_dir) / split_name
    cv_dir.mkdir(parents=True, exist_ok=True)

    original_mol_ids = data['mol_ids']
    test_indices = valid_indices[test_perm]
    test_mol_ids = original_mol_ids[test_indices]

    all_splits = []

    for i in range(n_splits):
        val_perm = folds[i]
        train_perm = np.concatenate([folds[j] for j in range(n_splits) if j != i])

        train_indices = valid_indices[train_perm]
        val_indices = valid_indices[val_perm]
        train_mol_ids = original_mol_ids[train_indices]
        val_mol_ids = original_mol_ids[val_indices]

        splits = {
            'train': {'indices': train_indices, 'mol_ids': train_mol_ids, 'size': len(train_indices)},
            'val': {'indices': val_indices, 'mol_ids': val_mol_ids, 'size': len(val_indices)},
            'test': {'indices': test_indices, 'mol_ids': test_mol_ids, 'size': len(test_indices)},
            'metadata': {
                'total_molecules': total_molecules,
                'available_molecules': total_available,
                'exclude_elements': exclude_elements if exclude_elements else [],
                'min_species': min_species,
                'molecules_excluded': total_excluded,
                'random_seed': random_seed,
                'split': i,
                'n_splits': n_splits,
                'test_fixed': True,
                'split_sizes': {
                    'train': len(train_indices),
                    'val': len(val_indices),
                    'test': len(test_indices)
                }
            }
        }

        split_dir = cv_dir / f"split_{i}"
        split_dir.mkdir(parents=True, exist_ok=True)

        with open(split_dir / "splits.pkl", 'wb') as f:
            pickle.dump(splits, f)

        np.savez_compressed(
            split_dir / "splits.npz",
            train_indices=train_indices, val_indices=val_indices, test_indices=test_indices,
            train_mol_ids=train_mol_ids, val_mol_ids=val_mol_ids, test_mol_ids=test_mol_ids,
            total_molecules=total_molecules, random_seed=random_seed
        )

        with open(split_dir / "splits_summary.txt", 'w') as f:
            f.write(f"CV Split {i}/{n_splits} Summary\n")
            f.write("=" * 30 + "\n\n")
            f.write(f"Dataset: {Path(data_path).name}\n")
            f.write(f"Total molecules in dataset: {total_molecules}\n")
            if exclude_elements or min_species is not None:
                if exclude_elements:
                    f.write(f"Excluded elements: {exclude_elements}\n")
                if min_species is not None:
                    f.write(f"Minimum species required: {min_species}\n")
                f.write(f"Molecules excluded by filters: {total_excluded}\n")
                f.write(f"Molecules retained: {total_available}\n")
            f.write(f"Available molecules: {total_available}\n")
            f.write(f"Random seed: {random_seed}\n\n")
            f.write("Split sizes:\n")
            f.write(f"  Training:   {len(train_indices):6d} molecules ({len(train_indices)/total_available*100:.1f}%)\n")
            f.write(f"  Validation: {len(val_indices):6d} molecules ({len(val_indices)/total_available*100:.1f}%)\n")
            f.write(f"  Test:       {len(test_indices):6d} molecules ({len(test_indices)/total_available*100:.1f}%) [fixed across all splits]\n")

        print(f"  split_{i}: train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}")
        all_splits.append(splits)

    with open(cv_dir / "cv_summary.txt", 'w') as f:
        f.write("CV Splits Summary\n")
        f.write("=================\n\n")
        f.write(f"Dataset: {Path(data_path).name}\n")
        f.write(f"n_splits: {n_splits} (k-fold, val size = pool / n_splits)\n")
        f.write(f"test_ratio: {test_ratio} (fixed test set, {n_test} molecules)\n")
        f.write(f"random_seed: {random_seed}\n\n")
        f.write(f"{'Split':<10} {'Train':>8} {'Val':>8} {'Test':>8}\n")
        f.write("-" * 36 + "\n")
        for i, s in enumerate(all_splits):
            f.write(f"split_{i:<4} {s['train']['size']:>8} {s['val']['size']:>8} {s['test']['size']:>8}\n")
        f.write(f"\nDirectories: {cv_dir}/split_{{0..{n_splits-1}}}/\n")

    print(f"\nCV splits saved to: {cv_dir}")
    return all_splits


def create_splits_from_ratios(
    data_path: str,
    output_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    exclude_elements: Optional[List[str]] = None,
    min_species: Optional[int] = None,
    split_name: Optional[str] = None
) -> Dict:
    data = np.load(data_path, allow_pickle=True)

    if 'mol_ids' not in data:
        raise ValueError(f"Dataset {data_path} must contain 'mol_ids' field")

    mol_ids = data['mol_ids']
    all_elements = data['all_elements']
    total_molecules = len(mol_ids)

    print(f"Loading dataset from {data_path}...")
    print(f"Total molecules available: {total_molecules}")

    filter_mask = np.ones(total_molecules, dtype=bool)

    if exclude_elements:
        print(f"Filtering out molecules containing: {exclude_elements}")
        exclusion_mask = np.array([
            not any(elem in mol_elements for elem in exclude_elements)
            for mol_elements in all_elements
        ])
        filter_mask &= exclusion_mask
        excluded_by_element = total_molecules - np.sum(exclusion_mask)
        print(f"Molecules excluded by element: {excluded_by_element}")

    if min_species is not None:
        print(f"Filtering molecules with fewer than {min_species} species")
        species_mask = np.array([
            len(set(mol_elements)) >= min_species
            for mol_elements in all_elements
        ])
        filter_mask &= species_mask
        excluded_by_species = total_molecules - np.sum(species_mask)
        print(f"Molecules excluded by min_species: {excluded_by_species}")

    valid_indices = np.where(filter_mask)[0]
    total_excluded = total_molecules - len(valid_indices)

    if exclude_elements or min_species is not None:
        print(f"Total molecules excluded: {total_excluded}")
        print(f"Molecules retained: {len(valid_indices)}")

    total_available = len(valid_indices)

    train_size = int(total_available * train_ratio)
    val_size = int(total_available * val_ratio)
    test_size = total_available - train_size - val_size

    print(f"Split sizes (from ratios {train_ratio}/{val_ratio}/{test_ratio}):")
    print(f"  Train: {train_size}, Val: {val_size}, Test: {test_size}")

    return create_dataset_splits(
        data_path=data_path,
        output_dir=output_dir,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        random_seed=random_seed,
        exclude_elements=exclude_elements,
        min_species=min_species,
        split_name=split_name
    )
