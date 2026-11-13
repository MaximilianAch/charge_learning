import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import os
import pickle
import gc
import psutil
import json
import time
from dataclasses import dataclass
from typing import Optional, List, Union
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from ase import Atoms
from dscribe.descriptors import SOAP

from sklearn.linear_model import Ridge
import pandas as pd

from .krr import CustomKernelRidge
from .element_utils import (
    filter_molecular_data_by_element,
    get_element_statistics,
    print_element_statistics
)
from pathlib import Path
from .config import TrainingConfig, DatasetConfig
from .data_splits import get_split_data, load_splits
from .periodic_table import ELEMENT_TO_ATOMIC_NUMBER, ELEMENT_NAMES

try:
    import sys
    from pathlib import Path
    ace_path = Path(__file__).parent / 'python-ace' / 'src'
    if str(ace_path) not in sys.path:
        sys.path.insert(0, str(ace_path))
    from pyace import BBasisConfiguration, ACEBEvaluator, ACECalculator, ACEBBasisSet
    from pyace.atomicenvironment import aseatoms_to_atomicenvironment
    ACE_AVAILABLE = True
except ImportError as e:
    ACE_AVAILABLE = False
    print(f"Warning: ACE not available: {e}")

@dataclass
class PreparedTrainingData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_coords_test: np.ndarray
    X_elements_test: np.ndarray
    y_charges_test: np.ndarray
    n_atoms_test: np.ndarray
    n_train_molecules: int
    n_val_molecules: int
    train_molecule_indices: np.ndarray
    val_molecule_indices: np.ndarray
    config: TrainingConfig
    lattice_vectors_test: Optional[np.ndarray] = None

@dataclass
class ModelResult:
    val_mae: float
    val_rmse: float
    model: Union[CustomKernelRidge, Ridge]
    y_pred_val: np.ndarray
    training_time: float
    lambda_reg: Optional[float] = None
    sigma: Optional[float] = None
    alpha: Optional[float] = None

    def get_metric(self, metric_name: str) -> float:
        if metric_name.lower() == 'mae':
            return self.val_mae
        elif metric_name.lower() == 'rmse':
            return self.val_rmse
        else:
            raise ValueError(f"Unknown metric: {metric_name}")

@dataclass
class LearningCurvePoint:
    train_size: int
    n_molecules: int
    val_mae: float
    val_rmse: float
    training_time: float

def print_memory_usage(stage=""):
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    print(f"Memory usage {stage}: {memory_mb:.1f} MB")
    return memory_mb

def convert_to_ase_atoms(coords, elements, species, lattice_vectors=None):
    atoms_list = []
    for i, (coord, elem) in enumerate(zip(coords, elements)):
        atomic_numbers = [ELEMENT_TO_ATOMIC_NUMBER[e] for e in elem]
        atoms = Atoms(numbers=atomic_numbers, positions=coord)
        if lattice_vectors is not None:
            atoms.cell = lattice_vectors[i]
            atoms.pbc = True
        atoms_list.append(atoms)
    return atoms_list

def load_data(config: TrainingConfig):
    print(f"\nLoading {config.dataset.name} dataset...")
    print(f"Data path: {config.dataset.data_path}")

    if config.dataset.use_predefined_splits:
        print(f"Using predefined splits from {config.dataset.splits_path}")

        train_data = get_split_data(config.dataset.data_path, config.dataset.splits_path, 'train')
        val_data = get_split_data(config.dataset.data_path, config.dataset.splits_path, 'val')
        test_data = get_split_data(config.dataset.data_path, config.dataset.splits_path, 'test')

        X_coords_train = train_data['all_coordinates']
        X_elements_train = train_data['all_elements']
        y_charges_train = train_data['all_charges']
        n_atoms_train = train_data['n_atoms']

        X_coords_val = val_data['all_coordinates']
        X_elements_val = val_data['all_elements']
        y_charges_val = val_data['all_charges']
        n_atoms_val = val_data['n_atoms']

        X_coords_test = test_data['all_coordinates']
        X_elements_test = test_data['all_elements']
        y_charges_test = test_data['all_charges']
        n_atoms_test = test_data['n_atoms']

        lattice_train = train_data.get('all_lattice_vectors')
        lattice_val = val_data.get('all_lattice_vectors')
        lattice_test = test_data.get('all_lattice_vectors')

    else:
        data = np.load(config.dataset.data_path, allow_pickle=True)

        X_coords = data['all_coordinates']
        X_elements = data['all_elements']
        y_charges = data['all_charges']
        n_atoms = data['n_atoms']
        all_lattice_vectors = data['all_lattice_vectors'] if 'all_lattice_vectors' in data else None

        if config.dataset.train_val_test_ratio is None:
            raise ValueError("train_val_test_ratio must be set when not using predefined splits")
        indices = np.arange(len(X_coords))
        train_ratio, val_ratio, test_ratio = config.dataset.train_val_test_ratio

        train_idx, temp_idx = train_test_split(indices, test_size=(val_ratio + test_ratio),
                                              random_state=config.seed)
        val_idx, test_idx = train_test_split(temp_idx,
                                            test_size=test_ratio/(val_ratio + test_ratio),
                                            random_state=config.seed)

        X_coords_train = X_coords[train_idx]
        X_coords_val = X_coords[val_idx]
        X_coords_test = X_coords[test_idx]

        X_elements_train = X_elements[train_idx]
        X_elements_val = X_elements[val_idx]
        X_elements_test = X_elements[test_idx]

        y_charges_train = y_charges[train_idx]
        y_charges_val = y_charges[val_idx]
        y_charges_test = y_charges[test_idx]

        n_atoms_train = n_atoms[train_idx]
        n_atoms_val = n_atoms[val_idx]
        n_atoms_test = n_atoms[test_idx]

        lattice_train = all_lattice_vectors[train_idx] if all_lattice_vectors is not None else None
        lattice_val = all_lattice_vectors[val_idx] if all_lattice_vectors is not None else None
        lattice_test = all_lattice_vectors[test_idx] if all_lattice_vectors is not None else None

    if config.subset.train_subset is not None:
        rng = np.random.default_rng(config.seed)
        idx = rng.choice(len(X_coords_train), size=config.subset.train_subset, replace=False)
        idx.sort()
        X_coords_train = X_coords_train[idx]
        X_elements_train = X_elements_train[idx]
        y_charges_train = y_charges_train[idx]
        n_atoms_train = n_atoms_train[idx]
        if lattice_train is not None:
            lattice_train = lattice_train[idx]
    elif config.subset.train_subset_atoms is not None:
        target_elements = config.target_element if isinstance(config.target_element, list) else [config.target_element]
        n_target_atoms = np.array([np.sum(np.isin(elems, target_elements)) for elems in X_elements_train])
        rng = np.random.default_rng(config.seed)
        shuffled = rng.permutation(len(X_coords_train))
        cumulative = np.cumsum(n_target_atoms[shuffled])
        n_mols = int(np.searchsorted(cumulative, config.subset.train_subset_atoms, side='left') + 1)
        idx = shuffled[:n_mols]
        X_coords_train = X_coords_train[idx]
        X_elements_train = X_elements_train[idx]
        y_charges_train = y_charges_train[idx]
        n_atoms_train = n_atoms_train[idx]
        if lattice_train is not None:
            lattice_train = lattice_train[idx]

    if config.subset.val_subset is not None:
        target_elements = config.target_element if isinstance(config.target_element, list) else [config.target_element]
        has_target = np.array([np.isin(elems, target_elements).any() for elems in X_elements_val], dtype=bool)
        idx = np.where(has_target)[0][:config.subset.val_subset]
        X_coords_val = X_coords_val[idx]
        X_elements_val = X_elements_val[idx]
        y_charges_val = y_charges_val[idx]
        n_atoms_val = n_atoms_val[idx]
        if lattice_val is not None:
            lattice_val = lattice_val[idx]

    if config.subset.test_subset is not None:
        X_coords_test = X_coords_test[:config.subset.test_subset]
        X_elements_test = X_elements_test[:config.subset.test_subset]
        y_charges_test = y_charges_test[:config.subset.test_subset]
        n_atoms_test = n_atoms_test[:config.subset.test_subset]
        if lattice_test is not None:
            lattice_test = lattice_test[:config.subset.test_subset]

    print(f"\nSplit sizes:")
    print(f"Train: {len(X_coords_train)} molecules")
    print(f"Val:   {len(X_coords_val)} molecules")
    print(f"Test:  {len(X_coords_test)} molecules")

    return {
        'train': (X_coords_train, X_elements_train, y_charges_train, n_atoms_train),
        'val': (X_coords_val, X_elements_val, y_charges_val, n_atoms_val),
        'test': (X_coords_test, X_elements_test, y_charges_test, n_atoms_test),
        'lattice_vectors': {
            'train': lattice_train,
            'val': lattice_val,
            'test': lattice_test
        }
    }

def calculate_soap_features(atoms_list, n_atoms_list, config: TrainingConfig, elements_list=None, target_element=None):
    print("Setting up SOAP descriptor...")
    soap_desc = SOAP(
        species=config.dataset.species,
        r_cut=config.soap.r_cut,
        n_max=config.soap.n_max,
        l_max=config.soap.l_max,
        periodic=config.dataset.periodic
    )

    filter_centers = elements_list is not None and target_element is not None
    print(f"Calculating SOAP features using parallel processing (n_jobs={config.soap.n_jobs})...")
    if filter_centers:
        print(f"Computing centers only for {target_element} atoms...")

    centers_list = []
    valid_atoms = []

    for i, (atoms, n_atom) in enumerate(zip(atoms_list, n_atoms_list)):
        if n_atom > 0:
            if filter_centers:
                centers = [j for j, elem in enumerate(elements_list[i][:n_atom]) if elem == target_element]
            else:
                centers = list(range(n_atom))
            centers_list.append(centers)
            valid_atoms.append(atoms)

    print(f"Processing {len(valid_atoms)} valid molecules...")

    all_features = soap_desc.create(valid_atoms, centers_list, n_jobs=config.soap.n_jobs)

    return all_features

def convert_to_ace_dataframe(coords_list, elements_list, charges_list, n_atoms_list):
    data = []
    for coords, elements, charges, n_atom in zip(coords_list, elements_list, charges_list, n_atoms_list):
        valid_coords = coords[:n_atom]
        valid_elements = elements[:n_atom]
        valid_charges = charges[:n_atom]

        atoms = Atoms(symbols=valid_elements, positions=valid_coords)

        data.append({
            'ase_atoms': atoms,
            'charges': valid_charges
        })

    return pd.DataFrame(data)

def create_ace_basis_config(config: TrainingConfig):
    from pyace import create_multispecies_basis_config

    potential_config = {
        'deltaSplineBins': 0.001,
        'elements': config.dataset.species,
        'embeddings': {
            'ALL': {
                'ndensity': 1,
                'fs_parameters': [1, 1],
                'npot': 'FinnisSinclairShiftedScaled',
                'rho_core_cut': 200000,
                'drho_core_cut': 250
            }
        },
        'bonds': {
            'ALL': {
                'radbase': config.ace.radbase,
                'rcut': config.ace.r_cut,
                'dcut': 0.01,
                'radparameters': config.ace.radparameters,
                'NameOfCutoffFunction': 'cos'
            }
        },
        'functions': {
            'ALL': {
                'nradmax_by_orders': config.ace.nradmax_by_orders,
                'lmax_by_orders': config.ace.lmax_by_orders,
                'nradbase': config.ace.nradbase
            }
        }
    }

    basis_config = create_multispecies_basis_config(potential_config)
    return basis_config

def _process_ace_molecule_batch(batch_data):
    molecules_data, basis_config, r_cut, func_ind_shift, num_funcs = batch_data

    beval = ACEBEvaluator(basis_config)
    calc = ACECalculator(beval)

    batch_projections = []
    batch_charges = []
    batch_elements = []

    for atoms, charges in molecules_data:
        ae = aseatoms_to_atomicenvironment(atoms, cutoff=r_cut)
        calc.compute(ae, compute_projections=True)

        projections = calc.projections
        symbols = atoms.get_chemical_symbols()

        for atom_idx, (species_type, proj) in enumerate(zip(ae.species_type, projections)):
            f_shift = func_ind_shift[species_type]
            n_func = len(proj)

            full_proj = np.zeros(num_funcs, dtype=np.float64)
            full_proj[f_shift:f_shift + n_func] = proj

            batch_projections.append(full_proj)
            batch_charges.append(charges[atom_idx])
            batch_elements.append(symbols[atom_idx])

    return (
        np.array(batch_projections, dtype=np.float64),
        np.array(batch_charges, dtype=np.float64),
        np.array(batch_elements, dtype=object),
        len(molecules_data)
    )

def calculate_ace_features(df, config: TrainingConfig, batch_size: int = 500):
    print("Setting up ACE basis configuration...")
    basis_config = create_ace_basis_config(config)

    beval = ACEBEvaluator(basis_config)
    calc = ACECalculator(beval)

    bbasis_set = ACEBBasisSet(basis_config)
    func_ind_shift = []
    num_funcs = 0
    for br1, br in zip(bbasis_set.basis_rank1, bbasis_set.basis):
        func_ind_shift.append(num_funcs)
        num_funcs += len(br1) + len(br)

    total_atoms = sum(len(row['ase_atoms']) for _, row in df.iterrows())

    print(f"ACE Basis Info:")
    print(f"  Structures: {len(df)}")
    print(f"  Total atoms: {total_atoms}")
    print(f"  Basis functions: {num_funcs}")

    n_workers = config.ace.n_workers if config.ace.n_workers > 1 else 1

    print(f"Calculating ACE features...")
    print(f"  Using {n_workers} worker(s)")

    try:
        from tqdm import tqdm
        use_tqdm = True
    except ImportError:
        use_tqdm = False
        print("  (Install tqdm for progress bar: pip install tqdm)")

    design_matrix = np.zeros((total_atoms, num_funcs), dtype=np.float64)
    charges_array = np.zeros(total_atoms, dtype=np.float64)
    elements_array = np.empty(total_atoms, dtype=object)

    atom_counter = 0

    if n_workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing as mp

        actual_workers = min(n_workers, mp.cpu_count())
        print(f"  Parallel processing with {actual_workers} workers")

        molecules_per_chunk = max(25, len(df) // (actual_workers * 2))
        num_chunks = (len(df) + molecules_per_chunk - 1) // molecules_per_chunk
        print(f"  Chunk size: {molecules_per_chunk} molecules/chunk, {num_chunks} chunks total")

        molecules_data = [(row['ase_atoms'], row['charges']) for _, row in df.iterrows()]

        chunks = [
            molecules_data[i:i+molecules_per_chunk]
            for i in range(0, len(molecules_data), molecules_per_chunk)
        ]

        batch_args = [
            (chunk, basis_config, config.ace.r_cut, func_ind_shift, num_funcs)
            for chunk in chunks
        ]

        with ProcessPoolExecutor(max_workers=actual_workers) as executor:
            if use_tqdm:
                pbar = tqdm(total=len(df), desc="Processing molecules", smoothing=0.1)

            futures = {executor.submit(_process_ace_molecule_batch, args): i
                      for i, args in enumerate(batch_args)}

            for future in as_completed(futures):
                batch_projections, batch_charges, batch_elements, n_mols = future.result()

                n_atoms_batch = len(batch_projections)
                design_matrix[atom_counter:atom_counter+n_atoms_batch] = batch_projections
                charges_array[atom_counter:atom_counter+n_atoms_batch] = batch_charges
                elements_array[atom_counter:atom_counter+n_atoms_batch] = batch_elements
                atom_counter += n_atoms_batch

                if use_tqdm:
                    pbar.update(n_mols)

            if use_tqdm:
                pbar.close()
    else:
        print("  Sequential processing (n_workers=1)")
        iterator = tqdm(df.iterrows(), total=len(df), desc="Processing molecules") if use_tqdm else df.iterrows()

        for idx, row in iterator:
            atoms = row['ase_atoms']
            charges = row['charges']
            n_atoms = len(atoms)

            ae = aseatoms_to_atomicenvironment(atoms, cutoff=config.ace.r_cut)
            calc.compute(ae, compute_projections=True)

            projections = calc.projections
            symbols = atoms.get_chemical_symbols()

            for atom_idx, (species_type, proj) in enumerate(zip(ae.species_type, projections)):
                f_shift = func_ind_shift[species_type]
                n_func = len(proj)

                design_matrix[atom_counter, f_shift:f_shift + n_func] = proj
                charges_array[atom_counter] = charges[atom_idx]
                elements_array[atom_counter] = symbols[atom_idx]
                atom_counter += 1

            if not use_tqdm and idx % 100 == 0:
                print(f"  Processed {idx}/{len(df)} molecules ({atom_counter}/{total_atoms} atoms)")

    if not use_tqdm:
        print(f"  Completed: {len(df)} molecules, {atom_counter} atoms")

    return design_matrix, charges_array, elements_array, num_funcs

def extract_element_features_and_targets(soap_features, elements_list, charges_list, n_atoms_list, target_element):
    X_features = []
    y_targets = []
    molecule_indices = []

    if isinstance(soap_features, np.ndarray):
        if soap_features.ndim == 2:
            soap_features = [soap_features]
    elif not isinstance(soap_features, list):
        soap_features = list(soap_features)

    for mol_idx, (mol_elements, mol_charges, n_atom) in enumerate(zip(elements_list, charges_list, n_atoms_list)):
        valid_elements = mol_elements[:n_atom]
        valid_charges = mol_charges[:n_atom]

        mol_soap = soap_features[mol_idx]

        target_row = 0
        for element, charge in zip(valid_elements, valid_charges):
            if element == target_element:
                X_features.append(mol_soap[target_row])
                y_targets.append(charge)
                molecule_indices.append(mol_idx)
                target_row += 1

    return np.array(X_features), np.array(y_targets), np.array(molecule_indices)

def prepare_training_data(config: TrainingConfig) -> PreparedTrainingData:
    print(f"\n=== Preparing training data for {config.target_element} ===")
    print_memory_usage("at start")

    data_splits = load_data(config)
    X_coords_train, X_elements_train, y_charges_train, n_atoms_train = data_splits['train']
    X_coords_val, X_elements_val, y_charges_val, n_atoms_val = data_splits['val']
    X_coords_test, X_elements_test, y_charges_test, n_atoms_test = data_splits['test']

    lv = data_splits['lattice_vectors'] if config.dataset.periodic else {}
    lattice_train = lv.get('train')
    lattice_val = lv.get('val')
    lattice_test = lv.get('test')

    print(f"\n=== Dataset Statistics ===")
    stats = get_element_statistics(X_coords_train, X_elements_train, y_charges_train, n_atoms_train)
    print_element_statistics(stats)

    print(f"\n=== Filtering data for {config.target_element} atoms ===")

    train_filtered = filter_molecular_data_by_element(
        X_coords_train, X_elements_train, y_charges_train, n_atoms_train, config.target_element,
        lattice_vectors=lattice_train
    )
    val_filtered = filter_molecular_data_by_element(
        X_coords_val, X_elements_val, y_charges_val, n_atoms_val, config.target_element,
        lattice_vectors=lattice_val
    )

    X_coords_train_filt = train_filtered['coordinates']
    X_elements_train_filt = train_filtered['elements']
    y_charges_train_filt = train_filtered['charges']
    n_atoms_train_filt = train_filtered['n_atoms']

    X_coords_val_filt = val_filtered['coordinates']
    X_elements_val_filt = val_filtered['elements']
    y_charges_val_filt = val_filtered['charges']
    n_atoms_val_filt = val_filtered['n_atoms']

    print(f"\n=== Converting to ASE Atoms objects ===")
    atoms_train = convert_to_ase_atoms(X_coords_train_filt, X_elements_train_filt, config.dataset.species,
                                       lattice_vectors=train_filtered.get('lattice_vectors'))
    atoms_val = convert_to_ase_atoms(X_coords_val_filt, X_elements_val_filt, config.dataset.species,
                                     lattice_vectors=val_filtered.get('lattice_vectors'))

    print("\n=== Calculating SOAP features ===")
    soap_train = calculate_soap_features(atoms_train, n_atoms_train_filt, config, X_elements_train_filt, config.target_element)
    print(f"Training SOAP calculation complete.")
    print_memory_usage("after training SOAP")

    soap_val = calculate_soap_features(atoms_val, n_atoms_val_filt, config, X_elements_val_filt, config.target_element)
    print(f"Validation SOAP calculation complete.")
    print_memory_usage("after validation SOAP")

    print(f"\n=== Extracting {config.target_element}-specific features and targets ===")

    X_train, y_train, train_mol_indices = extract_element_features_and_targets(
        soap_train, X_elements_train_filt, y_charges_train_filt, n_atoms_train_filt, config.target_element
    )
    X_val, y_val, val_mol_indices = extract_element_features_and_targets(
        soap_val, X_elements_val_filt, y_charges_val_filt, n_atoms_val_filt, config.target_element
    )

    print(f"Training data: {X_train.shape} features -> {y_train.shape} charges")
    print(f"Validation data: {X_val.shape} features -> {y_val.shape} charges")

    n_train_molecules = len(X_coords_train_filt)
    n_val_molecules = len(X_coords_val_filt)

    print("Cleaning up intermediate variables...")
    del X_coords_train_filt, X_elements_train_filt, y_charges_train_filt
    del X_coords_val_filt, X_elements_val_filt, y_charges_val_filt
    del atoms_train, atoms_val, soap_train, soap_val
    gc.collect()
    print_memory_usage("after preparing data")

    print(f"\n{config.target_element} charge statistics:")
    print(f"  Training - mean: {np.mean(y_train):.4f}, std: {np.std(y_train):.4f}, range: [{np.min(y_train):.4f}, {np.max(y_train):.4f}]")
    print(f"  Validation - mean: {np.mean(y_val):.4f}, std: {np.std(y_val):.4f}, range: [{np.min(y_val):.4f}, {np.max(y_val):.4f}]")

    return PreparedTrainingData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_coords_test=X_coords_test,
        X_elements_test=X_elements_test,
        y_charges_test=y_charges_test,
        n_atoms_test=n_atoms_test,
        n_train_molecules=n_train_molecules,
        n_val_molecules=n_val_molecules,
        train_molecule_indices=train_mol_indices,
        val_molecule_indices=val_mol_indices,
        config=config,
        lattice_vectors_test=lattice_test
    )

def prepare_ace_training_data(config: TrainingConfig) -> PreparedTrainingData:
    print(f"\n=== Preparing ACE training data for {config.target_element} ===")
    print_memory_usage("at start")

    data_splits = load_data(config)
    X_coords_train, X_elements_train, y_charges_train, n_atoms_train = data_splits['train']
    X_coords_val, X_elements_val, y_charges_val, n_atoms_val = data_splits['val']
    X_coords_test, X_elements_test, y_charges_test, n_atoms_test = data_splits['test']

    print(f"\n=== Dataset Statistics ===")
    stats = get_element_statistics(X_coords_train, X_elements_train, y_charges_train, n_atoms_train)
    print_element_statistics(stats)

    print(f"\n=== Filtering data for {config.target_element} atoms ===")

    train_filtered = filter_molecular_data_by_element(
        X_coords_train, X_elements_train, y_charges_train, n_atoms_train, config.target_element
    )
    val_filtered = filter_molecular_data_by_element(
        X_coords_val, X_elements_val, y_charges_val, n_atoms_val, config.target_element
    )

    X_coords_train_filt = train_filtered['coordinates']
    X_elements_train_filt = train_filtered['elements']
    y_charges_train_filt = train_filtered['charges']
    n_atoms_train_filt = train_filtered['n_atoms']

    X_coords_val_filt = val_filtered['coordinates']
    X_elements_val_filt = val_filtered['elements']
    y_charges_val_filt = val_filtered['charges']
    n_atoms_val_filt = val_filtered['n_atoms']

    print(f"\n=== Converting to ACE DataFrame format ===")
    train_df = convert_to_ace_dataframe(
        X_coords_train_filt, X_elements_train_filt, y_charges_train_filt, n_atoms_train_filt
    )
    val_df = convert_to_ace_dataframe(
        X_coords_val_filt, X_elements_val_filt, y_charges_val_filt, n_atoms_val_filt
    )

    print(f"  Train: {len(train_df)} molecules")
    print(f"  Val: {len(val_df)} molecules")

    print("\n=== Calculating ACE features ===")
    X_train, y_train, elements_train, num_funcs_train = calculate_ace_features(train_df, config)
    print(f"Training ACE calculation complete.")
    print_memory_usage("after training ACE")

    X_val, y_val, elements_val, num_funcs_val = calculate_ace_features(val_df, config)
    print(f"Validation ACE calculation complete.")
    print_memory_usage("after validation ACE")

    print(f"\n=== Extracting {config.target_element}-specific features and targets ===")

    train_mask = elements_train == config.target_element
    val_mask = elements_val == config.target_element

    X_train_element = X_train[train_mask]
    y_train_element = y_train[train_mask]

    X_val_element = X_val[val_mask]
    y_val_element = y_val[val_mask]

    print(f"Training data: {X_train_element.shape} features -> {y_train_element.shape} charges")
    print(f"Validation data: {X_val_element.shape} features -> {y_val_element.shape} charges")

    atom_counts_train = train_df['ase_atoms'].map(len).values
    atom_counts_val = val_df['ase_atoms'].map(len).values

    train_mol_indices = np.repeat(np.arange(len(train_df)), atom_counts_train)[train_mask]
    val_mol_indices = np.repeat(np.arange(len(val_df)), atom_counts_val)[val_mask]

    n_train_molecules = len(train_df)
    n_val_molecules = len(val_df)

    print("Cleaning up intermediate variables...")
    del train_df, val_df, X_train, X_val, y_train, y_val, elements_train, elements_val
    gc.collect()
    print_memory_usage("after preparing data")

    print(f"\n{config.target_element} charge statistics:")
    print(f"  Training - mean: {np.mean(y_train_element):.4f}, std: {np.std(y_train_element):.4f}, range: [{np.min(y_train_element):.4f}, {np.max(y_train_element):.4f}]")
    print(f"  Validation - mean: {np.mean(y_val_element):.4f}, std: {np.std(y_val_element):.4f}, range: [{np.min(y_val_element):.4f}, {np.max(y_val_element):.4f}]")

    return PreparedTrainingData(
        X_train=X_train_element,
        y_train=y_train_element,
        X_val=X_val_element,
        y_val=y_val_element,
        X_coords_test=X_coords_test,
        X_elements_test=X_elements_test,
        y_charges_test=y_charges_test,
        n_atoms_test=n_atoms_test,
        n_train_molecules=n_train_molecules,
        n_val_molecules=n_val_molecules,
        train_molecule_indices=train_mol_indices,
        val_molecule_indices=val_mol_indices,
        config=config
    )

def train_single_model(
    data: PreparedTrainingData,
    lambda_reg: float,
    sigma: float,
    verbose: bool = True
) -> ModelResult:
    if verbose:
        print(f"\n=== Training {data.config.target_element}-specific Kernel Ridge Regression model ===")
        print(f"  lambda_reg: {lambda_reg:.2e}")
        print(f"  sigma: {sigma:.2e}")
        print(f"  kernel: {data.config.krr.kernel}")
        print(f"  L2-normalised features: {data.config.krr.normalize}")
        print(f"  centred targets: {data.config.krr.centre}")

    start_time = time.time()

    model = CustomKernelRidge(lambda_reg=lambda_reg, kernel=data.config.krr.kernel, sigma=sigma,
                              normalize=data.config.krr.normalize, centre=data.config.krr.centre)
    if verbose:
        print("Fitting model using custom Cholesky implementation...")
    model.fit(data.X_train, data.y_train)

    if verbose:
        print("\n=== Making predictions ===")
    y_pred_val = model.predict(data.X_val)

    training_time = time.time() - start_time

    if verbose:
        print("\n=== Evaluation ===")
    mae = mean_absolute_error(data.y_val, y_pred_val)
    rmse = np.sqrt(mean_squared_error(data.y_val, y_pred_val))

    if verbose:
        print(f"Validation MAE: {mae:.4f}")
        print(f"Validation RMSE: {rmse:.4f}")
        print(f"Training time: {training_time:.2f}s")

        print(f"\nExample predictions vs targets:")
        for i in range(min(5, len(data.y_val))):
            print(f"  Pred: {y_pred_val[i]:.3f}, True: {data.y_val[i]:.3f}")

    return ModelResult(
        val_mae=mae,
        val_rmse=rmse,
        model=model,
        y_pred_val=y_pred_val,
        training_time=training_time,
        lambda_reg=lambda_reg,
        sigma=sigma
    )

def train_single_ridge_model(
    data: PreparedTrainingData,
    alpha: float,
    verbose: bool = True
) -> ModelResult:
    if verbose:
        print(f"\n=== Training {data.config.target_element}-specific Ridge Regression model ===")
        print(f"  alpha: {alpha:.2e}")
        print(f"  fit_intercept: {data.config.ridge.fit_intercept}")

    start_time = time.time()

    model = Ridge(
        alpha=alpha,
        fit_intercept=data.config.ridge.fit_intercept,
        random_state=data.config.seed
    )
    if verbose:
        print("Fitting model...")
    model.fit(data.X_train, data.y_train)

    if verbose:
        print("\n=== Making predictions ===")
    y_pred_val = model.predict(data.X_val)

    training_time = time.time() - start_time

    if verbose:
        print("\n=== Evaluation ===")
    mae = mean_absolute_error(data.y_val, y_pred_val)
    rmse = np.sqrt(mean_squared_error(data.y_val, y_pred_val))

    if verbose:
        print(f"Validation MAE: {mae:.4f}")
        print(f"Validation RMSE: {rmse:.4f}")
        print(f"Training time: {training_time:.2f}s")

        print(f"\nExample predictions vs targets:")
        for i in range(min(5, len(data.y_val))):
            print(f"  Pred: {y_pred_val[i]:.3f}, True: {data.y_val[i]:.3f}")

    return ModelResult(
        val_mae=mae,
        val_rmse=rmse,
        model=model,
        y_pred_val=y_pred_val,
        training_time=training_time,
        alpha=alpha
    )

def predict_and_save_additional(model, config: TrainingConfig):
    if config.additional_pred is None:
        return

    print(f"\n=== Making predictions on additional structures ({config.target_element}) ===")

    splits = load_splits(config.additional_pred.splits_path)
    raw = np.load(config.additional_pred.data_path, allow_pickle=True)
    indices = splits['test']['indices']

    add_coords = raw['all_coordinates'][indices]
    add_elements = raw['all_elements'][indices]
    add_charges = raw['all_charges'][indices]
    add_n_atoms = raw['n_atoms'][indices]
    add_mol_ids = raw['mol_ids'][indices] if 'mol_ids' in raw else None
    add_lattice = raw['all_lattice_vectors'][indices] if 'all_lattice_vectors' in raw else None

    element_mask = np.array([
        config.target_element in mol_elements[:n]
        for mol_elements, n in zip(add_elements, add_n_atoms)
    ])

    filtered = filter_molecular_data_by_element(
        add_coords, add_elements, add_charges, add_n_atoms, config.target_element,
        lattice_vectors=add_lattice if config.dataset.periodic else None
    )

    if len(filtered['coordinates']) == 0:
        print(f"No additional structures contain element {config.target_element}, skipping.")
        return

    filtered_mol_ids = add_mol_ids[element_mask] if add_mol_ids is not None else None

    atoms_list = convert_to_ase_atoms(
        filtered['coordinates'], filtered['elements'], config.dataset.species,
        lattice_vectors=filtered.get('lattice_vectors')
    )

    soap_feats = calculate_soap_features(
        atoms_list, filtered['n_atoms'], config, filtered['elements'], config.target_element
    )

    X_add, y_add, _ = extract_element_features_and_targets(
        soap_feats, filtered['elements'], filtered['charges'], filtered['n_atoms'], config.target_element
    )

    y_pred = model.predict(X_add)

    pred_dir = os.path.join(config.output_dir, 'test_predictions')
    os.makedirs(pred_dir, exist_ok=True)
    pred_path = os.path.join(pred_dir, f'additional_predictions_{config.target_element}.pkl')

    mol_data_out = {
        'coordinates': filtered['coordinates'],
        'elements': filtered['elements'],
        'n_atoms': filtered['n_atoms'],
    }
    if filtered_mol_ids is not None:
        mol_data_out['mol_ids'] = filtered_mol_ids
    if filtered.get('lattice_vectors') is not None:
        mol_data_out['lattice_vectors'] = filtered['lattice_vectors']

    with open(pred_path, 'wb') as f:
        pickle.dump({
            'element': config.target_element,
            'predictions': y_pred,
            'reference_charges': y_add,
            'molecular_data': mol_data_out,
            'source': {
                'data_path': config.additional_pred.data_path,
                'splits_path': config.additional_pred.splits_path,
            },
        }, f)

    print(f"Additional predictions saved to: {pred_path}")

    del atoms_list, soap_feats, X_add, y_add
    gc.collect()


def save_model_and_predictions(result: ModelResult, data: PreparedTrainingData, is_best: bool = True):
    is_ridge = data.config.descriptor_type == 'ace'
    model_type = 'ridge' if is_ridge else 'krr'
    descriptor = 'ACE' if is_ridge else 'SOAP'

    model_dir = os.path.join(data.config.output_dir, 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_filename = os.path.join(model_dir, f'{model_type}_model_{data.config.target_element}.pkl')

    hyperparameters = {}
    if is_ridge:
        hyperparameters = {
            'alpha': result.alpha,
            'fit_intercept': data.config.ridge.fit_intercept
        }
    else:
        hyperparameters = {
            'lambda_reg': result.lambda_reg,
            'sigma': result.sigma,
            'kernel': data.config.krr.kernel,
            'normalize': data.config.krr.normalize,
            'centre': data.config.krr.centre
        }

    # with open(model_filename, 'wb') as f:
    #     pickle.dump({
    #         'model': result.model,
    #         'config': data.config.to_dict(),
    #         'target_element': data.config.target_element,
    #         'hyperparameters': hyperparameters,
    #         'performance': {
    #             'val_mae': result.val_mae,
    #             'val_rmse': result.val_rmse
    #         },
    #         'training_stats': {
    #             'n_train_atoms': len(data.y_train),
    #             'n_val_atoms': len(data.y_val),
    #             'n_train_molecules': data.n_train_molecules,
    #             'n_val_molecules': data.n_val_molecules,
    #             'training_time_seconds': result.training_time
    #         },
    #         'is_best_from_grid_search': is_best
    #     }, f)

    # print(f"\nModel saved to: {model_filename}")

    if data.config.skip_test_eval:
        print(f"\n{data.config.target_element}-based charge prediction model trained successfully!")
        return None, None

    print(f"\n=== Making predictions on test set ===")

    test_filtered = filter_molecular_data_by_element(
        data.X_coords_test, data.X_elements_test, data.y_charges_test, data.n_atoms_test, data.config.target_element,
        lattice_vectors=data.lattice_vectors_test if data.config.dataset.periodic else None
    )

    print(f"Test data filtered: {len(test_filtered['coordinates'])} molecules containing {data.config.target_element}")

    if len(test_filtered['coordinates']) > 0:
        if is_ridge:
            test_df = convert_to_ace_dataframe(
                test_filtered['coordinates'], test_filtered['elements'],
                test_filtered['charges'], test_filtered['n_atoms']
            )
            X_test_full, y_test_full, elements_test, _ = calculate_ace_features(test_df, data.config)
            print(f"Test ACE calculation complete.")

            test_mask = elements_test == data.config.target_element

            X_test = X_test_full[test_mask]
            y_test = y_test_full[test_mask]
        else:
            atoms_test = convert_to_ase_atoms(
                test_filtered['coordinates'], test_filtered['elements'], data.config.dataset.species,
                lattice_vectors=test_filtered.get('lattice_vectors')
            )

            soap_test = calculate_soap_features(atoms_test, test_filtered['n_atoms'], data.config, test_filtered['elements'], data.config.target_element)
            print(f"Test SOAP calculation complete.")

            X_test, y_test, _ = extract_element_features_and_targets(
                soap_test, test_filtered['elements'], test_filtered['charges'],
                test_filtered['n_atoms'], data.config.target_element
            )

        print(f"Test data: {X_test.shape} features -> {y_test.shape} charges")

        y_pred_test = result.model.predict(X_test)

        test_mae = mean_absolute_error(y_test, y_pred_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

        print(f"\nTest Set Evaluation:")
        print(f"Test MAE: {test_mae:.4f}")
        print(f"Test RMSE: {test_rmse:.4f}")

        test_predictions = {
            'element': data.config.target_element,
            'test_predictions': y_pred_test,
            'test_targets': y_test,
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'molecular_data': {
                'coordinates': test_filtered['coordinates'],
                'elements': test_filtered['elements'],
                'n_atoms': test_filtered['n_atoms']
            }
        }

        test_pred_dir = os.path.join(data.config.output_dir, 'test_predictions')
        os.makedirs(test_pred_dir, exist_ok=True)
        test_pred_filename = os.path.join(test_pred_dir, f'test_predictions_{data.config.target_element}.pkl')

        with open(test_pred_filename, 'wb') as f:
            pickle.dump(test_predictions, f)

        print(f"Test predictions saved to: {test_pred_filename}")

        if is_ridge:
            del test_df, X_test_full, X_test, y_test, y_pred_test
        else:
            del atoms_test, soap_test, X_test, y_test, y_pred_test
        gc.collect()

    print(f"\n{data.config.target_element}-based charge prediction model trained successfully!")
    returned_test_mae = test_mae if len(test_filtered['coordinates']) > 0 else None
    returned_test_rmse = test_rmse if len(test_filtered['coordinates']) > 0 else None

    plot_dir = os.path.join(data.config.output_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    val_pred_data = {
        'element': data.config.target_element,
        'dataset': data.config.dataset.name,
        'descriptor': descriptor,
        'model_type': model_type,
        'val_mae': result.val_mae,
        'val_rmse': result.val_rmse,
        'test_mae': test_mae if len(test_filtered['coordinates']) > 0 else None,
        'test_rmse': test_rmse if len(test_filtered['coordinates']) > 0 else None,
        'y_true': data.y_val.tolist(),
        'y_pred': result.y_pred_val.tolist(),
    }
    val_pred_filename = os.path.join(plot_dir, f'predictions_{data.config.target_element}_{data.config.dataset.name}.json')
    with open(val_pred_filename, 'w') as f:
        json.dump(val_pred_data, f)
    print(f"Validation predictions saved to: {val_pred_filename}")

    print(f"\n=== Creating {data.config.target_element}-specific Prediction Plot ===")
    fig, ax = plt.subplots(figsize=(8, 7))

    y_true_plot = data.y_val
    y_pred_plot = result.y_pred_val

    min_val = min(np.min(y_true_plot), np.min(y_pred_plot))
    max_val = max(np.max(y_true_plot), np.max(y_pred_plot))
    margin = 0.05 * (max_val - min_val)
    lim = (min_val - margin, max_val + margin)

    bins = 100
    h, xedges, yedges = np.histogram2d(y_true_plot, y_pred_plot, bins=bins, range=[lim, lim])
    xidx = np.clip(np.searchsorted(xedges, y_true_plot) - 1, 0, bins - 1)
    yidx = np.clip(np.searchsorted(yedges, y_pred_plot) - 1, 0, bins - 1)
    density = h[xidx, yidx]

    order = np.argsort(density)
    sc = ax.scatter(
        y_true_plot[order], y_pred_plot[order],
        c=density[order], cmap='viridis', norm=LogNorm(),
        s=5, edgecolors='none', alpha=0.6,
    )
    fig.colorbar(sc, ax=ax, label='Density')

    ax.plot(lim, lim, 'r--', linewidth=1, label='Perfect Prediction')

    ax.set_xlabel(f'True {data.config.target_element} Charge', fontsize=14)
    ax.set_ylabel(f'Predicted {data.config.target_element} Charge', fontsize=14)

    full_element_name = ELEMENT_NAMES.get(data.config.target_element, data.config.target_element)

    ax.set_title(f'{full_element_name}\nMAE: {result.val_mae:.4f}, RMSE: {result.val_rmse:.4f}', fontsize=15)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()

    plot_filename = os.path.join(plot_dir, f'predictions_{data.config.target_element}_{data.config.dataset.name}.png')

    fig.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {plot_filename}")

    plt.close('all')

    return returned_test_mae, returned_test_rmse

def generate_learning_curve(
    data: PreparedTrainingData,
    best_lambda: float,
    best_sigma: float,
    train_sizes: List[int],
    train_sizes_in_atoms: bool = False,
) -> List[LearningCurvePoint]:
    print(f"\n{'='*70}")
    print(f"Generating learning curve with best hyperparameters")
    print(f"lambda_reg={best_lambda:.2e}, sigma={best_sigma:.2e}")
    unit = "atoms" if train_sizes_in_atoms else "molecules"
    print(f"Train sizes ({unit}): {train_sizes}")
    print(f"{'='*70}")

    results = []
    unique_molecules = np.unique(data.train_molecule_indices)
    max_molecules = len(unique_molecules)

    if train_sizes_in_atoms:
        atoms_per_mol = np.array([
            np.sum(data.train_molecule_indices == m) for m in unique_molecules
        ])
        cumulative_atoms = np.cumsum(atoms_per_mol)

    for size in sorted(train_sizes):
        if train_sizes_in_atoms:
            n_mols = int(np.searchsorted(cumulative_atoms, size, side='left') + 1)
            if n_mols > max_molecules:
                print(f"Warning: Requested train_size {size} atoms exceeds available {cumulative_atoms[-1]} atoms, skipping")
                continue
            selected_molecules = unique_molecules[:n_mols]
        else:
            if size > max_molecules:
                print(f"Warning: Requested train_size {size} molecules exceeds available {max_molecules} molecules, skipping")
                continue
            selected_molecules = unique_molecules[:size]

        atom_mask = np.isin(data.train_molecule_indices, selected_molecules)

        X_train_subset = data.X_train[atom_mask]
        y_train_subset = data.y_train[atom_mask]

        n_molecules = n_mols if train_sizes_in_atoms else size
        n_atoms = len(X_train_subset)

        print(f"\nTraining with {n_molecules} molecules ({n_atoms} atoms)...")

        start_time = time.time()
        model = CustomKernelRidge(lambda_reg=best_lambda, kernel=data.config.krr.kernel, sigma=best_sigma,
                                  normalize=data.config.krr.normalize, centre=data.config.krr.centre)
        model.fit(X_train_subset, y_train_subset)
        training_time = time.time() - start_time

        y_pred_val = model.predict(data.X_val)
        val_mae = mean_absolute_error(data.y_val, y_pred_val)
        val_rmse = np.sqrt(mean_squared_error(data.y_val, y_pred_val))

        results.append(LearningCurvePoint(
            train_size=n_atoms,
            n_molecules=n_molecules,
            val_mae=val_mae,
            val_rmse=val_rmse,
            training_time=training_time
        ))

        print(f"  Train size: {n_molecules} molecules ({n_atoms} atoms): MAE={val_mae:.6f}, RMSE={val_rmse:.6f}, Time={training_time:.2f}s")

        del model, y_pred_val
        gc.collect()

    print(f"\n{'='*70}")
    print(f"Learning curve generation complete")
    print(f"{'='*70}")

    return results

def save_learning_curve(
    learning_curve_points: List[LearningCurvePoint],
    output_dir: str,
    element: str
):
    lc_data = {
        'element': element,
        'points': [
            {
                'train_size_atoms': pt.train_size,
                'train_size_molecules': pt.n_molecules,
                'val_mae': pt.val_mae,
                'val_rmse': pt.val_rmse,
                'training_time_seconds': pt.training_time
            }
            for pt in learning_curve_points
        ]
    }

    plot_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)
    json_path = os.path.join(plot_dir, f'learning_curve_{element}.json')

    with open(json_path, 'w') as f:
        json.dump(lc_data, f, indent=2)

    print(f"\nLearning curve data saved to: {json_path}")

def plot_learning_curve(
    learning_curve_points: List[LearningCurvePoint],
    output_dir: str,
    element: str,
    dataset_name: str,
    full_training_result: Optional[ModelResult] = None,
    full_training_data: Optional[PreparedTrainingData] = None
):
    if not learning_curve_points:
        return

    train_sizes_atoms = [pt.train_size for pt in learning_curve_points]
    train_sizes_molecules = [pt.n_molecules for pt in learning_curve_points]
    val_maes = [pt.val_mae for pt in learning_curve_points]

    if full_training_result is not None and full_training_data is not None:
        full_train_size_atoms = len(full_training_data.y_train)
        full_train_size_molecules = len(np.unique(full_training_data.train_molecule_indices))
        train_sizes_atoms.append(full_train_size_atoms)
        train_sizes_molecules.append(full_train_size_molecules)
        val_maes.append(full_training_result.val_mae)

    full_element_name = ELEMENT_NAMES.get(element, element)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    ax1.loglog(train_sizes_atoms, val_maes, 'o-', linewidth=2, markersize=8)
    ax1.set_xlabel('Training Set Size (atoms)', fontsize=14)
    ax1.set_ylabel('Validation MAE', fontsize=14)
    ax1.set_title(f'Learning Curve: {full_element_name} - MAE vs Atoms', fontsize=16)
    ax1.grid(True, alpha=0.3, which='both')
    ax1.tick_params(which='both', labelsize=12)
    ax1.minorticks_on()

    ax2.loglog(train_sizes_molecules, val_maes, 'o-', linewidth=2, markersize=8, color='orangered')
    ax2.set_xlabel('Training Set Size (molecules)', fontsize=14)
    ax2.set_ylabel('Validation MAE', fontsize=14)
    ax2.set_title(f'Learning Curve: {full_element_name} - MAE vs Molecules', fontsize=16)
    ax2.grid(True, alpha=0.3, which='both')
    ax2.tick_params(which='both', labelsize=12)
    ax2.minorticks_on()

    plt.tight_layout()

    plot_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)
    plot_filename = os.path.join(plot_dir, f'learning_curve_{element}_{dataset_name}.png')

    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Learning curve plot saved to: {plot_filename}")

    plt.close()

def save_grid_search_summary(
    results: List[ModelResult],
    best_result: ModelResult,
    config: TrainingConfig,
    total_time: float,
    data: PreparedTrainingData,
    learning_curve_points: Optional[List[LearningCurvePoint]] = None,
    test_mae: Optional[float] = None,
    test_rmse: Optional[float] = None
):
    summary_dir = os.path.join(config.output_dir, 'grid_search_results')
    os.makedirs(summary_dir, exist_ok=True)

    metric_name = config.krr.selection_metric

    summary_data = {
        'target_element': config.target_element,
        'dataset': config.dataset.name,
        'selection_metric': metric_name,
        'soap_config': {
            'r_cut': config.soap.r_cut,
            'n_max': config.soap.n_max,
            'l_max': config.soap.l_max
        },
        'training_statistics': {
            'n_train_atoms': len(data.y_train),
            'n_train_molecules': data.n_train_molecules,
            'n_val_atoms': len(data.y_val),
            'n_val_molecules': data.n_val_molecules
        },
        'best_hyperparameters': {
            'lambda_reg': best_result.lambda_reg,
            'sigma': best_result.sigma,
            'val_mae': best_result.val_mae,
            'val_rmse': best_result.val_rmse,
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'training_time_seconds': best_result.training_time
        },
        'timing': {
            'total_training_time_seconds': total_time,
            'total_training_time_formatted': f"{total_time/60:.2f} min" if total_time > 60 else f"{total_time:.2f} s"
        },
        'all_results': [
            {
                'lambda_reg': r.lambda_reg,
                'sigma': r.sigma,
                'val_mae': r.val_mae,
                'val_rmse': r.val_rmse,
                'training_time_seconds': r.training_time,
                'is_best': (r.lambda_reg == best_result.lambda_reg and
                           r.sigma == best_result.sigma)
            }
            for r in results
        ]
    }

    if learning_curve_points is not None:
        summary_data['learning_curve'] = {
            'enabled': True,
            'points': [
                {
                    'train_size_atoms': pt.train_size,
                    'train_size_molecules': pt.n_molecules,
                    'val_mae': pt.val_mae,
                    'val_rmse': pt.val_rmse,
                    'training_time_seconds': pt.training_time
                }
                for pt in learning_curve_points
            ]
        }

    json_file = os.path.join(
        summary_dir,
        f'grid_search_summary_{config.target_element}.json'
    )
    with open(json_file, 'w') as f:
        json.dump(summary_data, f, indent=2)

    print(f"\nGrid search JSON summary saved to: {json_file}")

    txt_file = os.path.join(
        summary_dir,
        f'grid_search_summary_{config.target_element}.txt'
    )
    with open(txt_file, 'w') as f:
        f.write(f"Grid Search Results for {config.target_element}\n")
        f.write("="*70 + "\n\n")

        f.write("Configuration:\n")
        f.write("-"*70 + "\n")
        f.write(f"Target element: {config.target_element}\n")
        f.write(f"Output directory: {config.output_dir}\n")
        f.write(f"Random seed: {config.seed}\n\n")

        f.write("Dataset Configuration:\n")
        f.write(f"  Name: {config.dataset.name}\n")
        f.write(f"  Data path: {config.dataset.data_path}\n")
        f.write(f"  Species: {config.dataset.species}\n")
        f.write(f"  Use predefined splits: {config.dataset.use_predefined_splits}\n")
        if config.dataset.use_predefined_splits:
            f.write(f"  Splits path: {config.dataset.splits_path}\n")
        if config.dataset.param_label:
            f.write(f"  Param label: {config.dataset.param_label}\n")
        if not config.dataset.use_predefined_splits:
            f.write(f"  Train/Val/Test ratio: {config.dataset.train_val_test_ratio}\n")
        f.write("\n")

        f.write("SOAP Configuration:\n")
        f.write(f"  r_cut: {config.soap.r_cut}\n")
        f.write(f"  n_max: {config.soap.n_max}\n")
        f.write(f"  l_max: {config.soap.l_max}\n")
        f.write(f"  n_jobs: {config.soap.n_jobs}\n")
        f.write("\n")

        f.write("KRR Configuration:\n")
        f.write(f"  lambda_reg: {config.krr.lambda_reg}\n")
        f.write(f"  sigma: {config.krr.sigma}\n")
        f.write(f"  kernel: {config.krr.kernel}\n")
        f.write(f"  selection_metric: {metric_name.upper()}\n")
        f.write("\n")

        f.write("Subset Configuration:\n")
        if isinstance(config.subset, list):
            for idx, subset in enumerate(config.subset):
                f.write(f"  Element {idx}: train={subset.train_subset}, train_atoms={subset.train_subset_atoms}, val={subset.val_subset}, test={subset.test_subset}\n")
        else:
            f.write(f"  Train subset: {config.subset.train_subset}\n")
            f.write(f"  Train subset atoms: {config.subset.train_subset_atoms}\n")
            f.write(f"  Val subset: {config.subset.val_subset}\n")
            f.write(f"  Test subset: {config.subset.test_subset}\n")
        f.write("\n")

        f.write("Training Statistics:\n")
        f.write(f"  Training atoms: {len(data.y_train)}\n")
        f.write(f"  Training molecules: {data.n_train_molecules}\n")
        f.write(f"  Validation atoms: {len(data.y_val)}\n")
        f.write(f"  Validation molecules: {data.n_val_molecules}\n")
        f.write("\n")

        f.write("="*70 + "\n\n")

        if total_time > 60:
            f.write(f"Total training time: {total_time/60:.2f} min ({total_time:.2f} s)\n\n")
        else:
            f.write(f"Total training time: {total_time:.2f} s\n\n")

        f.write("Best Hyperparameters:\n")
        f.write(f"  lambda_reg:     {best_result.lambda_reg:.6e}\n")
        f.write(f"  sigma:          {best_result.sigma:.6e}\n")
        f.write(f"  Val MAE:        {best_result.val_mae:.6f}\n")
        f.write(f"  Val RMSE:       {best_result.val_rmse:.6f}\n")
        if test_mae is not None:
            f.write(f"  Test MAE:       {test_mae:.6f}\n")
            f.write(f"  Test RMSE:      {test_rmse:.6f}\n")
        f.write(f"  Training time:  {best_result.training_time:.2f} s\n\n")

        f.write(f"All Results (sorted by {metric_name.upper()}):\n")
        f.write("-"*90 + "\n")
        f.write(f"{'Lambda':<12} {'Sigma':<12} {'Val MAE':<12} {'Val RMSE':<12} {'Time (s)':<12} {'Best'}\n")
        f.write("-"*90 + "\n")

        sorted_results = sorted(results, key=lambda r: r.get_metric(metric_name))
        for r in sorted_results:
            is_best = (r.lambda_reg == best_result.lambda_reg and
                      r.sigma == best_result.sigma)
            marker = " <--" if is_best else ""
            f.write(f"{r.lambda_reg:<12.4e} {r.sigma:<12.4e} "
                   f"{r.val_mae:<12.6f} {r.val_rmse:<12.6f} {r.training_time:<12.2f}{marker}\n")

        if learning_curve_points is not None and len(learning_curve_points) > 0:
            f.write("\n" + "="*70 + "\n\n")
            f.write("Learning Curve Results:\n")
            f.write("-"*70 + "\n")
            f.write(f"Best hyperparameters used: lambda={best_result.lambda_reg:.2e}, sigma={best_result.sigma:.2e}\n\n")
            f.write(f"{'Atoms':<12} {'Molecules':<12} {'Val MAE':<15} {'Val RMSE':<15} {'Time (s)':<15}\n")
            f.write("-"*70 + "\n")
            for pt in learning_curve_points:
                f.write(f"{pt.train_size:<12} {pt.n_molecules:<12} {pt.val_mae:<15.6f} {pt.val_rmse:<15.6f} {pt.training_time:<15.2f}\n")

    print(f"Grid search text summary saved to: {txt_file}")

def train_model_with_grid_search(config: TrainingConfig):
    print(f"Training {config.target_element}-specific charge prediction model")
    print(f"Dataset: {config.dataset.name}")
    print(f"Descriptor: {config.descriptor_type.upper()}")

    if config.descriptor_type == 'soap':
        return train_model_with_grid_search_soap(config)
    elif config.descriptor_type == 'ace':
        if not ACE_AVAILABLE:
            raise RuntimeError("ACE descriptor requested but ACE modules not available")
        return train_model_with_grid_search_ace(config)
    else:
        raise ValueError(f"Unknown descriptor type: {config.descriptor_type}")

def train_model_with_grid_search_soap(config: TrainingConfig):
    print(f"\nHyperparameters:")
    print(f"  SOAP: r_cut={config.soap.r_cut}, n_max={config.soap.n_max}, l_max={config.soap.l_max}")
    print(f"  KRR: lambda={config.krr.lambda_reg}, sigma={config.krr.sigma}, kernel={config.krr.kernel}")
    print(f"  Species: {config.dataset.species}")

    if not config.krr.is_grid_search():
        print("\n=== Training single model (no grid search) ===")
        single_model_start_time = time.time()

        data = prepare_training_data(config)

        lambda_reg = config.krr.lambda_reg if isinstance(config.krr.lambda_reg, float) else config.krr.lambda_reg[0]
        sigma = config.krr.sigma if isinstance(config.krr.sigma, float) else config.krr.sigma[0]

        result = train_single_model(data, lambda_reg, sigma, verbose=True)
        save_model_and_predictions(result, data, is_best=True)
        predict_and_save_additional(result.model, config)

        total_time = time.time() - single_model_start_time

        if config.learning_curve.enabled:
            learning_curve_points = generate_learning_curve(
                data=data,
                best_lambda=lambda_reg,
                best_sigma=sigma,
                train_sizes=config.learning_curve.train_sizes,
                train_sizes_in_atoms=config.learning_curve.train_sizes_in_atoms,
            )
            save_learning_curve(learning_curve_points, config.output_dir, config.target_element)
            plot_learning_curve(
                learning_curve_points,
                config.output_dir,
                config.target_element,
                config.dataset.name,
                full_training_result=result,
                full_training_data=data
            )

        print(f"\n=== Training Complete ===")
        if total_time > 60:
            print(f"Total time: {total_time/60:.2f} min ({total_time:.2f} s)")
        else:
            print(f"Total time: {total_time:.2f} s")

        print("\n=== Final Memory Cleanup ===")
        del data, result
        gc.collect()
        print("Final cleanup completed")
        print_memory_usage("after final cleanup")
        return

    print("\n=== Starting hyperparameter grid search ===")
    param_combinations = config.krr.get_grid_params()
    n_combinations = len(param_combinations)
    print(f"Total combinations to evaluate: {n_combinations}")
    print(f"Parameter grid:")
    lambda_list = config.krr.lambda_reg if isinstance(config.krr.lambda_reg, list) else [config.krr.lambda_reg]
    sigma_list = config.krr.sigma if isinstance(config.krr.sigma, list) else [config.krr.sigma]
    print(f"  lambda_reg: {lambda_list}")
    print(f"  sigma: {sigma_list}")
    print(f"Selection metric: {config.krr.selection_metric.upper()}")

    grid_search_start_time = time.time()

    data = prepare_training_data(config)

    results: List[ModelResult] = []
    best_result: Optional[ModelResult] = None
    best_metric = float('inf')
    metric_name = config.krr.selection_metric

    for idx, (lambda_reg, sigma) in enumerate(param_combinations, 1):
        print(f"\n{'='*60}")
        print(f"Training model {idx}/{n_combinations}: lambda={lambda_reg:.2e}, sigma={sigma:.2e}")
        print(f"{'='*60}")

        result = train_single_model(data, lambda_reg, sigma, verbose=False)
        results.append(result)

        print(f"Results: MAE={result.val_mae:.4f}, RMSE={result.val_rmse:.4f}, Time={result.training_time:.2f}s")

        current_metric = result.get_metric(metric_name)
        if current_metric < best_metric:
            if best_result is not None:
                del best_result.model
                gc.collect()

            best_metric = current_metric
            best_result = result
            print(f"*** New best model! ({metric_name.upper()}: {best_metric:.4f}) ***")

            if config.save_model:
                print(f"Saving best model...")
                model_dir = os.path.join(config.output_dir, 'models')
                os.makedirs(model_dir, exist_ok=True)
                model_filename = os.path.join(model_dir, f'krr_model_{config.target_element}.pkl')

                with open(model_filename, 'wb') as f:
                    pickle.dump({
                        'model': result.model,
                        'config': config.to_dict(),
                        'target_element': config.target_element,
                        'hyperparameters': {
                            'lambda_reg': result.lambda_reg,
                            'sigma': result.sigma,
                            'kernel': config.krr.kernel
                        },
                        'performance': {
                            'val_mae': result.val_mae,
                            'val_rmse': result.val_rmse
                        },
                        'training_stats': {
                            'n_train_atoms': len(data.y_train),
                            'n_val_atoms': len(data.y_val),
                            'n_train_molecules': data.n_train_molecules,
                            'n_val_molecules': data.n_val_molecules,
                            'training_time_seconds': result.training_time
                        },
                        'is_best_from_grid_search': True
                    }, f)
                print(f"Best model saved to: {model_filename}")
        else:
            del result.model
            gc.collect()

    total_grid_search_time = time.time() - grid_search_start_time

    learning_curve_points = None
    if config.learning_curve.enabled:
        learning_curve_points = generate_learning_curve(
            data=data,
            best_lambda=best_result.lambda_reg,
            best_sigma=best_result.sigma,
            train_sizes=config.learning_curve.train_sizes,
            train_sizes_in_atoms=config.learning_curve.train_sizes_in_atoms,
        )
        save_learning_curve(learning_curve_points, config.output_dir, config.target_element)
        plot_learning_curve(
            learning_curve_points,
            config.output_dir,
            config.target_element,
            config.dataset.name,
            full_training_result=best_result,
            full_training_data=data
        )

    print(f"\n{'='*60}")
    print(f"Evaluating best model on test set")
    print(f"Best hyperparameters: lambda={best_result.lambda_reg:.2e}, sigma={best_result.sigma:.2e}")
    print(f"Best validation {metric_name.upper()}: {best_metric:.4f}")
    print(f"{'='*60}")

    test_mae, test_rmse = save_model_and_predictions(best_result, data, is_best=True)
    predict_and_save_additional(best_result.model, config)

    save_grid_search_summary(results, best_result, config, total_grid_search_time, data, learning_curve_points,
                             test_mae=test_mae, test_rmse=test_rmse)

    print(f"\n{'='*60}")
    print(f"Grid search complete!")
    print(f"Best model: lambda={best_result.lambda_reg:.2e}, sigma={best_result.sigma:.2e}")
    print(f"Best validation {metric_name.upper()}: {best_metric:.4f}")
    if total_grid_search_time > 60:
        print(f"Total training time: {total_grid_search_time/60:.2f} min ({total_grid_search_time:.2f} s)")
    else:
        print(f"Total training time: {total_grid_search_time:.2f} s")
    print(f"{'='*60}")

    print("\n=== Final Memory Cleanup ===")
    del data, results, best_result
    gc.collect()
    print("Final cleanup completed")
    print_memory_usage("after final cleanup")

def generate_learning_curve_ridge(
    data: PreparedTrainingData,
    best_alpha: float,
    train_sizes: List[int],
    train_sizes_in_atoms: bool = False,
) -> List[LearningCurvePoint]:
    print(f"\n{'='*70}")
    print(f"Generating learning curve with best hyperparameters")
    print(f"alpha={best_alpha:.2e}")
    unit = "atoms" if train_sizes_in_atoms else "molecules"
    print(f"Train sizes ({unit}): {train_sizes}")
    print(f"{'='*70}")

    results = []
    unique_molecules = np.unique(data.train_molecule_indices)
    max_molecules = len(unique_molecules)

    if train_sizes_in_atoms:
        atoms_per_mol = np.array([
            np.sum(data.train_molecule_indices == m) for m in unique_molecules
        ])
        cumulative_atoms = np.cumsum(atoms_per_mol)

    for size in sorted(train_sizes):
        if train_sizes_in_atoms:
            n_mols = int(np.searchsorted(cumulative_atoms, size, side='left') + 1)
            if n_mols > max_molecules:
                print(f"Warning: Requested train_size {size} atoms exceeds available {cumulative_atoms[-1]} atoms, skipping")
                continue
            selected_molecules = unique_molecules[:n_mols]
        else:
            if size > max_molecules:
                print(f"Warning: Requested train_size {size} molecules exceeds available {max_molecules} molecules, skipping")
                continue
            selected_molecules = unique_molecules[:size]

        atom_mask = np.isin(data.train_molecule_indices, selected_molecules)

        X_train_subset = data.X_train[atom_mask]
        y_train_subset = data.y_train[atom_mask]

        n_molecules = n_mols if train_sizes_in_atoms else size
        n_atoms = len(X_train_subset)

        print(f"\nTraining with {n_molecules} molecules ({n_atoms} atoms)...")

        start_time = time.time()
        model = Ridge(alpha=best_alpha, fit_intercept=data.config.ridge.fit_intercept, random_state=data.config.seed)
        model.fit(X_train_subset, y_train_subset)
        training_time = time.time() - start_time

        y_pred_val = model.predict(data.X_val)
        val_mae = mean_absolute_error(data.y_val, y_pred_val)
        val_rmse = np.sqrt(mean_squared_error(data.y_val, y_pred_val))

        results.append(LearningCurvePoint(
            train_size=n_atoms,
            n_molecules=n_molecules,
            val_mae=val_mae,
            val_rmse=val_rmse,
            training_time=training_time
        ))

        print(f"  Train size: {n_molecules} molecules ({n_atoms} atoms): MAE={val_mae:.6f}, RMSE={val_rmse:.6f}, Time={training_time:.2f}s")

        del model, y_pred_val
        gc.collect()

    print(f"\n{'='*70}")
    print(f"Learning curve generation complete")
    print(f"{'='*70}")

    return results

def save_grid_search_summary_ridge(
    results: List[ModelResult],
    best_result: ModelResult,
    config: TrainingConfig,
    total_time: float,
    data: PreparedTrainingData,
    learning_curve_points: Optional[List[LearningCurvePoint]] = None,
    test_mae: Optional[float] = None,
    test_rmse: Optional[float] = None
):
    summary_dir = os.path.join(config.output_dir, 'grid_search_results')
    os.makedirs(summary_dir, exist_ok=True)

    metric_name = config.ridge.selection_metric

    summary_data = {
        'target_element': config.target_element,
        'dataset': config.dataset.name,
        'descriptor': 'ACE',
        'model': 'Ridge',
        'selection_metric': metric_name,
        'ace_config': {
            'r_cut': config.ace.r_cut,
            'nradmax_by_orders': config.ace.nradmax_by_orders,
            'lmax_by_orders': config.ace.lmax_by_orders,
            'nradbase': config.ace.nradbase
        },
        'training_statistics': {
            'n_train_atoms': len(data.y_train),
            'n_train_molecules': data.n_train_molecules,
            'n_val_atoms': len(data.y_val),
            'n_val_molecules': data.n_val_molecules
        },
        'best_hyperparameters': {
            'alpha': best_result.alpha,
            'val_mae': best_result.val_mae,
            'val_rmse': best_result.val_rmse,
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'training_time_seconds': best_result.training_time
        },
        'timing': {
            'total_training_time_seconds': total_time,
            'total_training_time_formatted': f"{total_time/60:.2f} min" if total_time > 60 else f"{total_time:.2f} s"
        },
        'all_results': [
            {
                'alpha': r.alpha,
                'val_mae': r.val_mae,
                'val_rmse': r.val_rmse,
                'training_time_seconds': r.training_time,
                'is_best': (r.alpha == best_result.alpha)
            }
            for r in results
        ]
    }

    if learning_curve_points is not None:
        summary_data['learning_curve'] = {
            'enabled': True,
            'points': [
                {
                    'train_size_atoms': pt.train_size,
                    'train_size_molecules': pt.n_molecules,
                    'val_mae': pt.val_mae,
                    'val_rmse': pt.val_rmse,
                    'training_time_seconds': pt.training_time
                }
                for pt in learning_curve_points
            ]
        }

    json_file = os.path.join(summary_dir, f'grid_search_summary_{config.target_element}.json')
    with open(json_file, 'w') as f:
        json.dump(summary_data, f, indent=2)

    print(f"\nGrid search JSON summary saved to: {json_file}")

    txt_file = os.path.join(summary_dir, f'grid_search_summary_{config.target_element}.txt')
    with open(txt_file, 'w') as f:
        f.write(f"Ridge Regression Grid Search Summary - {config.target_element}\n")
        f.write(f"{'='*70}\n\n")
        f.write(f"Dataset: {config.dataset.name}\n")
        f.write(f"Descriptor: ACE\n")
        f.write(f"Selection Metric: {metric_name.upper()}\n\n")
        f.write(f"ACE Configuration:\n")
        f.write(f"  r_cut: {config.ace.r_cut}\n")
        f.write(f"  nradmax_by_orders: {config.ace.nradmax_by_orders}\n")
        f.write(f"  lmax_by_orders: {config.ace.lmax_by_orders}\n")
        f.write(f"  nradbase: {config.ace.nradbase}\n\n")
        f.write(f"Training Statistics:\n")
        f.write(f"  Train atoms: {len(data.y_train)}\n")
        f.write(f"  Train molecules: {data.n_train_molecules}\n")
        f.write(f"  Val atoms: {len(data.y_val)}\n")
        f.write(f"  Val molecules: {data.n_val_molecules}\n\n")
        f.write(f"Best Hyperparameters:\n")
        f.write(f"  alpha: {best_result.alpha:.2e}\n")
        f.write(f"  Validation MAE: {best_result.val_mae:.6f}\n")
        f.write(f"  Validation RMSE: {best_result.val_rmse:.6f}\n")
        if test_mae is not None:
            f.write(f"  Test MAE: {test_mae:.6f}\n")
            f.write(f"  Test RMSE: {test_rmse:.6f}\n")
        f.write(f"  Training time: {best_result.training_time:.2f}s\n\n")
        f.write(f"Total Training Time: {summary_data['timing']['total_training_time_formatted']}\n\n")
        f.write(f"All Grid Search Results:\n")
        f.write(f"{'Alpha':<15} {'Val MAE':<15} {'Val RMSE':<15} {'Time (s)':<15} {'Best':<10}\n")
        f.write(f"{'-'*70}\n")
        for r in results:
            is_best_marker = '*' if r.alpha == best_result.alpha else ''
            f.write(f"{r.alpha:<15.2e} {r.val_mae:<15.6f} {r.val_rmse:<15.6f} {r.training_time:<15.2f} {is_best_marker:<10}\n")

        if learning_curve_points is not None:
            f.write(f"\n\nLearning Curve:\n")
            f.write(f"{'Train Atoms':<12} {'Molecules':<12} {'Val MAE':<15} {'Val RMSE':<15} {'Time (s)':<15}\n")
            f.write(f"{'-'*70}\n")
            for pt in learning_curve_points:
                f.write(f"{pt.train_size:<12} {pt.n_molecules:<12} {pt.val_mae:<15.6f} {pt.val_rmse:<15.6f} {pt.training_time:<15.2f}\n")

    print(f"Grid search text summary saved to: {txt_file}")

def train_model_with_grid_search_ace(config: TrainingConfig):
    print(f"\nHyperparameters:")
    print(f"  ACE: r_cut={config.ace.r_cut}, nradmax={config.ace.nradmax_by_orders}, lmax={config.ace.lmax_by_orders}")
    print(f"  Ridge: alpha={config.ridge.alpha}, fit_intercept={config.ridge.fit_intercept}")
    print(f"  Species: {config.dataset.species}")

    if not config.ridge.is_grid_search():
        print("\n=== Training single model (no grid search) ===")
        single_model_start_time = time.time()

        data = prepare_ace_training_data(config)

        alpha = config.ridge.alpha if isinstance(config.ridge.alpha, float) else config.ridge.alpha[0]

        result = train_single_ridge_model(data, alpha, verbose=True)
        save_model_and_predictions(result, data, is_best=True)

        total_time = time.time() - single_model_start_time

        if config.learning_curve.enabled:
            learning_curve_points = generate_learning_curve_ridge(
                data=data,
                best_alpha=alpha,
                train_sizes=config.learning_curve.train_sizes,
                train_sizes_in_atoms=config.learning_curve.train_sizes_in_atoms,
            )
            save_learning_curve(learning_curve_points, config.output_dir, config.target_element)
            plot_learning_curve(
                learning_curve_points,
                config.output_dir,
                config.target_element,
                config.dataset.name,
                full_training_result=result,
                full_training_data=data
            )

        print(f"\n=== Training Complete ===")
        if total_time > 60:
            print(f"Total time: {total_time/60:.2f} min ({total_time:.2f} s)")
        else:
            print(f"Total time: {total_time:.2f} s")

        print("\n=== Final Memory Cleanup ===")
        del data, result
        gc.collect()
        print("Final cleanup completed")
        print_memory_usage("after final cleanup")
        return

    print("\n=== Starting hyperparameter grid search ===")
    alpha_values = config.ridge.get_grid_params()
    n_combinations = len(alpha_values)
    print(f"Total combinations to evaluate: {n_combinations}")
    print(f"Parameter grid:")
    print(f"  alpha: {alpha_values}")
    print(f"Selection metric: {config.ridge.selection_metric.upper()}")

    grid_search_start_time = time.time()

    data = prepare_ace_training_data(config)

    results: List[ModelResult] = []
    best_result: Optional[ModelResult] = None
    best_metric = float('inf')
    metric_name = config.ridge.selection_metric

    for idx, alpha in enumerate(alpha_values, 1):
        print(f"\n{'='*60}")
        print(f"Training model {idx}/{n_combinations}: alpha={alpha:.2e}")
        print(f"{'='*60}")

        result = train_single_ridge_model(data, alpha, verbose=False)
        results.append(result)

        print(f"Results: MAE={result.val_mae:.4f}, RMSE={result.val_rmse:.4f}, Time={result.training_time:.2f}s")

        current_metric = result.get_metric(metric_name)
        if current_metric < best_metric:
            if best_result is not None:
                del best_result.model
                gc.collect()

            best_metric = current_metric
            best_result = result
            print(f"*** New best model! ({metric_name.upper()}: {best_metric:.4f}) ***")

            if config.save_model:
                print(f"Saving best model...")
                model_dir = os.path.join(config.output_dir, 'models')
                os.makedirs(model_dir, exist_ok=True)
                model_filename = os.path.join(model_dir, f'ridge_model_{config.target_element}.pkl')

                with open(model_filename, 'wb') as f:
                    pickle.dump({
                        'model': result.model,
                        'config': config.to_dict(),
                        'target_element': config.target_element,
                        'hyperparameters': {
                            'alpha': result.alpha,
                            'fit_intercept': config.ridge.fit_intercept
                        },
                        'performance': {
                            'val_mae': result.val_mae,
                            'val_rmse': result.val_rmse
                        },
                        'training_stats': {
                            'n_train_atoms': len(data.y_train),
                            'n_val_atoms': len(data.y_val),
                            'n_train_molecules': data.n_train_molecules,
                            'n_val_molecules': data.n_val_molecules,
                            'training_time_seconds': result.training_time
                        },
                        'is_best_from_grid_search': True
                    }, f)
                print(f"Best model saved to: {model_filename}")
        else:
            del result.model
            gc.collect()

    total_grid_search_time = time.time() - grid_search_start_time

    learning_curve_points = None
    if config.learning_curve.enabled:
        learning_curve_points = generate_learning_curve_ridge(
            data=data,
            best_alpha=best_result.alpha,
            train_sizes=config.learning_curve.train_sizes
        )
        save_learning_curve(learning_curve_points, config.output_dir, config.target_element)
        plot_learning_curve(
            learning_curve_points,
            config.output_dir,
            config.target_element,
            config.dataset.name,
            full_training_result=best_result,
            full_training_data=data
        )

    print(f"\n{'='*60}")
    print(f"Evaluating best model on test set")
    print(f"Best hyperparameter: alpha={best_result.alpha:.2e}")
    print(f"Best validation {metric_name.upper()}: {best_metric:.4f}")
    print(f"{'='*60}")

    test_mae, test_rmse = save_model_and_predictions(best_result, data, is_best=True)

    save_grid_search_summary_ridge(results, best_result, config, total_grid_search_time, data, learning_curve_points,
                                   test_mae=test_mae, test_rmse=test_rmse)

    print(f"\n{'='*60}")
    print(f"Grid search complete!")
    print(f"Best model: alpha={best_result.alpha:.2e}")
    print(f"Best validation {metric_name.upper()}: {best_metric:.4f}")
    if total_grid_search_time > 60:
        print(f"Total training time: {total_grid_search_time/60:.2f} min ({total_grid_search_time:.2f} s)")
    else:
        print(f"Total training time: {total_grid_search_time:.2f} s")
    print(f"{'='*60}")

    print("\n=== Final Memory Cleanup ===")
    del data, results, best_result
    gc.collect()
    print("Final cleanup completed")
    print_memory_usage("after final cleanup")

def train_model(config: TrainingConfig):
    return train_model_with_grid_search(config)


def train_model_cv(config: TrainingConfig):
    cv_root = Path(config.dataset.cv_splits_path)
    split_dirs = sorted(d for d in cv_root.iterdir() if d.is_dir() and d.name.startswith("split_"))
    if not split_dirs:
        raise FileNotFoundError(f"No split directories found under {cv_root}")

    element = config.target_element

    for split_dir in split_dirs:
        split_dataset = DatasetConfig(
            name=config.dataset.name,
            data_path=config.dataset.data_path,
            species=config.dataset.species,
            use_predefined_splits=True,
            splits_path=str(split_dir),
            param_label=config.dataset.param_label,
            train_val_test_ratio=config.dataset.train_val_test_ratio,
            periodic=config.dataset.periodic,
            cv_splits_path=None,
        )
        split_config = TrainingConfig(
            dataset=split_dataset,
            target_element=element,
            output_dir=os.path.join(config.output_dir, split_dir.name),
            descriptor_type=config.descriptor_type,
            soap=config.soap,
            ace=config.ace,
            krr=config.krr,
            ridge=config.ridge,
            subset=config.subset,
            learning_curve=config.learning_curve,
            seed=config.seed,
            skip_test_eval=True,
            save_model=config.save_model,
        )
        train_model(split_config)

    is_ridge = config.descriptor_type == 'ace'
    per_split = []
    combined_results = {}

    for split_dir in split_dirs:
        summary_path = os.path.join(
            config.output_dir, split_dir.name,
            'grid_search_results', f'grid_search_summary_{element}.json'
        )
        split_entry = {'split': split_dir.name}
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                gs = json.load(f)
            metric = gs['selection_metric']
            best = gs['best_hyperparameters']
            if is_ridge:
                split_entry['best_alpha'] = best['alpha']
            else:
                split_entry['best_lambda_reg'] = best['lambda_reg']
                split_entry['best_sigma'] = best['sigma']
            split_entry[f'best_val_{metric}'] = best[f'val_{metric}']

            for r in gs['all_results']:
                key = r['alpha'] if is_ridge else (r['lambda_reg'], r['sigma'])
                combined_results.setdefault(key, []).append(r[f'val_{metric}'])

        per_split.append(split_entry)

    recommended_hyperparameters = None
    if combined_results:
        best_key = min(combined_results, key=lambda k: float(np.mean(combined_results[k])))
        best_mean = float(np.mean(combined_results[best_key]))
        best_std = float(np.std(combined_results[best_key], ddof=1)) if len(combined_results[best_key]) > 1 else 0.0
        if is_ridge:
            recommended_hyperparameters = {
                'alpha': best_key,
                f'mean_val_{metric}': best_mean,
                f'std_val_{metric}': best_std,
                'selection_metric': metric,
            }
        else:
            recommended_hyperparameters = {
                'lambda_reg': best_key[0],
                'sigma': best_key[1],
                f'mean_val_{metric}': best_mean,
                f'std_val_{metric}': best_std,
                'selection_metric': metric,
            }

    cv_results = {
        'element': element,
        'dataset': config.dataset.name,
        'n_splits': len(split_dirs),
        'per_split': per_split,
        'recommended_hyperparameters': recommended_hyperparameters,
    }
    os.makedirs(config.output_dir, exist_ok=True)
    cv_json = os.path.join(config.output_dir, f'cv_results_{element}.json')
    with open(cv_json, 'w') as f:
        json.dump(cv_results, f, indent=2)
    if recommended_hyperparameters:
        if is_ridge:
            print(f"\nCV {element}: recommended alpha={recommended_hyperparameters['alpha']:.2e} "
                  f"(mean val {metric}={best_mean:.4f}±{best_std:.4f})")
        else:
            print(f"\nCV {element}: recommended lambda={recommended_hyperparameters['lambda_reg']:.2e}, "
                  f"sigma={recommended_hyperparameters['sigma']:.2e} "
                  f"(mean val {metric}={best_mean:.4f}±{best_std:.4f})")
    print(f"CV results saved to: {cv_json}")

