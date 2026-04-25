#!/usr/bin/env python3
"""
Create train/validation/test splits for any charge dataset using JSON configuration.

Usage:
    python scripts/ml/create_data_splits.py configs/split_configs/cuzno_splits.json
    python scripts/ml/create_data_splits.py configs/split_configs/nio_splits.json
"""
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))

from charge_learning.ml import create_dataset_splits, create_splits_from_ratios, create_cv_splits

def create_splits_from_config(config_path: str):
    config_path = Path(config_path)
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, 'r') as f:
        config = json.load(f)

    data_path = config['data_path']
    output_dir = config['output_dir']
    random_seed = config.get('seed', 42)
    exclude_elements = config.get('exclude_elements', None)
    min_species = config.get('min_species', None)
    split_name = config.get('split_name', None)

    if not Path(data_path).exists():
        print(f"ERROR: Data file not found: {data_path}")
        sys.exit(1)

    print(f"\nLoading config from {config_path}")
    print(f"  Data: {data_path}")
    print(f"  Output: {output_dir}")

    if 'train_size' in config:
        train_size = config['train_size']
        val_size = config['val_size']
        test_size = config['test_size']

        print(f"  Train: {train_size}, Val: {val_size}, Test: {test_size}")
        if exclude_elements:
            print(f"  Excluding: {exclude_elements}")
        if min_species is not None:
            print(f"  Min species: {min_species}")

        create_dataset_splits(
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

    elif 'train_ratio' in config:
        train_ratio = config['train_ratio']
        val_ratio = config['val_ratio']
        test_ratio = config['test_ratio']

        if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and 0 < test_ratio < 1):
            print("ERROR: All ratios must be between 0 and 1")
            sys.exit(1)
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            print("ERROR: Ratios must sum to 1.0")
            sys.exit(1)

        print(f"  Ratios: {train_ratio}/{val_ratio}/{test_ratio}")
        if exclude_elements:
            print(f"  Excluding: {exclude_elements}")
        if min_species is not None:
            print(f"  Min species: {min_species}")

        create_splits_from_ratios(
            data_path=data_path,
            output_dir=output_dir,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
            exclude_elements=exclude_elements,
            min_species=min_species,
            split_name=split_name
        )

    elif 'n_cv_splits' in config:
        n_splits = config['n_cv_splits']
        test_ratio = config.get('test_ratio', 0.20)

        print(f"  n_cv_splits: {n_splits}, test_ratio: {test_ratio}")
        if exclude_elements:
            print(f"  Excluding: {exclude_elements}")
        if min_species is not None:
            print(f"  Min species: {min_species}")

        create_cv_splits(
            data_path=data_path,
            output_dir=output_dir,
            n_splits=n_splits,
            test_ratio=test_ratio,
            random_seed=random_seed,
            exclude_elements=exclude_elements,
            min_species=min_species,
            split_name=split_name,
        )

    else:
        print("ERROR: Config must specify either train_size/val_size/test_size, train_ratio/val_ratio/test_ratio, or n_cv_splits")
        sys.exit(1)

    print("\n✓ Splits created successfully!")

def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/ml/create_data_splits.py <config.json>")
        print("\nExamples:")
        print("  python scripts/ml/create_data_splits.py configs/split_configs/cuzno_splits.json")
        print("  python scripts/ml/create_data_splits.py configs/split_configs/nio_splits.json")
        sys.exit(1)

    config_path = sys.argv[1]

    try:
        create_splits_from_config(config_path)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
