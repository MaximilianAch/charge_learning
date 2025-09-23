#!/usr/bin/env python3
"""
Carbon-specific charge prediction model training script.

This script trains a SOAP + Kernel Ridge Regression model specifically for predicting
DFTB charges of carbon atoms in QM9 molecules. The model is trained only on carbon
atoms but uses the full molecular environment for SOAP descriptors.
"""
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import pickle
import gc
from sklearn.metrics import mean_absolute_error, mean_squared_error
import psutil
from sklearn.model_selection import train_test_split
from krr import CustomKernelRidge
from ase import Atoms
from dscribe.descriptors import SOAP
from element_utils import (
    filter_atoms_by_element,
    filter_molecular_data_by_element,
    convert_to_ase_atoms_element_specific,
    get_element_statistics,
    print_element_statistics
)

# Add the splits directory to the path to import the data splitting functions
sys.path.append('/home/achmaxim/Research/charge_learning/qm9/splits')
from create_data_splits import get_split_data

def print_memory_usage(stage=""):
    """Print current memory usage"""
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    print(f"Memory usage {stage}: {memory_mb:.1f} MB")
    return memory_mb

# Target element
TARGET_ELEMENT = 'C'

# Hyperparameters
seed = 42
use_full_splits = True  # Set to False to use subset for testing
subset_size = 1000  # Only used if use_full_splits is False

# Subset parameters for splits (None means use full split)
train_subset = 8000  # e.g., 5000 to use first 5000 training samples ### 8000
val_subset = 1000    # e.g., 1000 to use first 1000 validation samples
test_subset = None   # Use full test split for production run

# SOAP parameters - include all species for environmental information
soap_r_cut = 6.0
soap_n_max = 8
soap_l_max = 6

# KRR parameters
krr_lambda = 1e-3    # regularization parameter
krr_sigma = 1e-6     # RBF kernel sigma parameter
krr_kernel = 'rbf'   # kernel type: 'rbf' or 'linear'

print(f"Training {TARGET_ELEMENT}-specific charge prediction model")
print_memory_usage("at start")
print(f"Hyperparameters:")
print(f"  Use full splits: {use_full_splits}")
if not use_full_splits:
    print(f"  Dataset size: {subset_size}")
if train_subset or val_subset or test_subset:
    print(f"  Subset limits: train={train_subset}, val={val_subset}, test={test_subset}")
print(f"  SOAP: r_cut={soap_r_cut}, n_max={soap_n_max}, l_max={soap_l_max}")
print(f"  KRR: lambda={krr_lambda}, sigma={krr_sigma}, kernel={krr_kernel}")

# Load data using proper splits
print("\nLoading dataset with proper train/val/test splits...")

if use_full_splits:
    # Use the predefined splits from the splits directory
    print("Loading training split (100k molecules)...")
    train_data = get_split_data('train', split_dir='100k_10k_10k_no_F')
    print("Loading validation split (10k molecules)...")
    val_data = get_split_data('val', split_dir='100k_10k_10k_no_F')
    print("Loading test split (10k molecules)...")
    test_data = get_split_data('test', split_dir='100k_10k_10k_no_F')

    # Extract data arrays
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

    # Apply subset limits if specified
    if train_subset is not None:
        X_coords_train = X_coords_train[:train_subset]
        X_elements_train = X_elements_train[:train_subset]
        y_charges_train = y_charges_train[:train_subset]
        n_atoms_train = n_atoms_train[:train_subset]

    if val_subset is not None:
        X_coords_val = X_coords_val[:val_subset]
        X_elements_val = X_elements_val[:val_subset]
        y_charges_val = y_charges_val[:val_subset]
        n_atoms_val = n_atoms_val[:val_subset]

    if test_subset is not None:
        X_coords_test = X_coords_test[:test_subset]
        X_elements_test = X_elements_test[:test_subset]
        y_charges_test = y_charges_test[:test_subset]
        n_atoms_test = n_atoms_test[:test_subset]

    print(f"\nSplit sizes:")
    print(f"Train: {len(X_coords_train)} molecules")
    print(f"Val:   {len(X_coords_val)} molecules")
    print(f"Test:  {len(X_coords_test)} molecules")

else:
    # Fallback to subset for testing
    print(f"Using subset of {subset_size} molecules for proof of concept")
    data = np.load('/home/achmaxim/Research/charge_learning/qm9/data_processing/qm9_charges_dataset.npz', allow_pickle=True)

    # Get variable-length arrays (no padding)
    X_coords = data['all_coordinates'][:subset_size]
    X_elements = data['all_elements'][:subset_size]
    y_charges = data['all_charges'][:subset_size]
    n_atoms = data['n_atoms'][:subset_size]

    # Split into train/val/test (70/15/15)
    indices = np.arange(len(X_coords))
    train_idx, temp_idx = train_test_split(indices, test_size=0.3, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=seed)

    # Create train/val/test data
    X_coords_train, X_coords_val, X_coords_test = X_coords[train_idx], X_coords[val_idx], X_coords[test_idx]
    X_elements_train, X_elements_val, X_elements_test = X_elements[train_idx], X_elements[val_idx], X_elements[test_idx]
    y_charges_train, y_charges_val, y_charges_test = y_charges[train_idx], y_charges[val_idx], y_charges[test_idx]
    n_atoms_train, n_atoms_val, n_atoms_test = n_atoms[train_idx], n_atoms[val_idx], n_atoms[test_idx]

    print(f"\nSplit sizes:")
    print(f"Train: {len(train_idx)} ({100*len(train_idx)/len(indices):.0f}%)")
    print(f"Val:   {len(val_idx)} ({100*len(val_idx)/len(indices):.0f}%)")
    print(f"Test:  {len(test_idx)} ({100*len(test_idx)/len(indices):.0f}%)")

# Print dataset statistics
print(f"\n=== Dataset Statistics ===")
stats = get_element_statistics(X_coords_train, X_elements_train, y_charges_train, n_atoms_train)
print_element_statistics(stats)

print(f"\n=== Filtering data for {TARGET_ELEMENT} atoms ===")

# Filter training data to include only molecules with carbon atoms (but keep full molecular context)
train_filtered = filter_molecular_data_by_element(
    X_coords_train, X_elements_train, y_charges_train, n_atoms_train, TARGET_ELEMENT
)
val_filtered = filter_molecular_data_by_element(
    X_coords_val, X_elements_val, y_charges_val, n_atoms_val, TARGET_ELEMENT
)

# Extract filtered data
X_coords_train_filt = train_filtered['coordinates']
X_elements_train_filt = train_filtered['elements']
y_charges_train_filt = train_filtered['charges']
n_atoms_train_filt = train_filtered['n_atoms']

X_coords_val_filt = val_filtered['coordinates']
X_elements_val_filt = val_filtered['elements']
y_charges_val_filt = val_filtered['charges']
n_atoms_val_filt = val_filtered['n_atoms']

print(f"\n=== Converting to ASE Atoms objects ===")
# Convert filtered data to ASE Atoms
atoms_train = convert_to_ase_atoms_element_specific(X_coords_train_filt, X_elements_train_filt, TARGET_ELEMENT)
atoms_val = convert_to_ase_atoms_element_specific(X_coords_val_filt, X_elements_val_filt, TARGET_ELEMENT)

def calculate_soap_features_parallel(atoms_list, n_atoms_list, n_jobs=-1):
    """Calculate SOAP descriptors using parallel processing"""
    print("Setting up SOAP descriptor...")
    # Include all species for complete environmental information
    soap_desc = SOAP(species=["C", "H", "O", "N", "F"], r_cut=soap_r_cut, n_max=soap_n_max, l_max=soap_l_max)

    print(f"Calculating SOAP features using parallel processing (n_jobs={n_jobs})...")

    # Prepare centers for each molecule
    centers_list = []
    valid_atoms = []

    for i, (atoms, n_atom) in enumerate(zip(atoms_list, n_atoms_list)):
        if n_atom > 0:  # Skip empty molecules
            centers_list.append(list(range(n_atom)))
            valid_atoms.append(atoms)

    print(f"Processing {len(valid_atoms)} valid molecules...")

    # Use parallel processing in SOAP calculation
    all_features = soap_desc.create(valid_atoms, centers_list, n_jobs=32)

    return all_features

print("\n=== Calculating SOAP features ===")
# Calculate SOAP features using parallel processing
soap_train = calculate_soap_features_parallel(atoms_train, n_atoms_train_filt, n_jobs=32)
print(f"Training SOAP calculation complete.")
print_memory_usage("after training SOAP")

soap_val = calculate_soap_features_parallel(atoms_val, n_atoms_val_filt, n_jobs=32)
print(f"Validation SOAP calculation complete.")
print_memory_usage("after validation SOAP")

print(f"\n=== Extracting {TARGET_ELEMENT}-specific features and targets ===")

# Extract only carbon atom features and charges
def extract_element_features_and_targets(soap_features, elements_list, charges_list, n_atoms_list, target_element):
    """Extract features and targets for only the target element atoms"""
    X_features = []
    y_targets = []

    for mol_idx, (mol_elements, mol_charges, n_atom) in enumerate(zip(elements_list, charges_list, n_atoms_list)):
        # Get valid atoms for this molecule
        valid_elements = mol_elements[:n_atom]
        valid_charges = mol_charges[:n_atom]

        # Get SOAP features for this molecule
        mol_soap = soap_features[mol_idx]

        # Find target element atoms
        for atom_idx, (element, charge) in enumerate(zip(valid_elements, valid_charges)):
            if element == target_element:
                # Extract SOAP features for this specific atom
                X_features.append(mol_soap[atom_idx])
                y_targets.append(charge)

    return np.array(X_features), np.array(y_targets)

X_train_C, y_train_C = extract_element_features_and_targets(
    soap_train, X_elements_train_filt, y_charges_train_filt, n_atoms_train_filt, TARGET_ELEMENT
)
X_val_C, y_val_C = extract_element_features_and_targets(
    soap_val, X_elements_val_filt, y_charges_val_filt, n_atoms_val_filt, TARGET_ELEMENT
)

print(f"Training data: {X_train_C.shape} features -> {y_train_C.shape} charges")
print(f"Validation data: {X_val_C.shape} features -> {y_val_C.shape} charges")

print(f"\n{TARGET_ELEMENT} charge statistics:")
print(f"  Training - mean: {np.mean(y_train_C):.4f}, std: {np.std(y_train_C):.4f}, range: [{np.min(y_train_C):.4f}, {np.max(y_train_C):.4f}]")
print(f"  Validation - mean: {np.mean(y_val_C):.4f}, std: {np.std(y_val_C):.4f}, range: [{np.min(y_val_C):.4f}, {np.max(y_val_C):.4f}]")

print(f"\n=== Training {TARGET_ELEMENT}-specific Kernel Ridge Regression model ===")
# Train Custom Kernel Ridge model with explicit Cholesky decomposition
model = CustomKernelRidge(lambda_reg=krr_lambda, kernel=krr_kernel, sigma=krr_sigma)
print("Fitting model using custom Cholesky implementation...")
model.fit(X_train_C, y_train_C)

print("\n=== Making predictions ===")
y_pred_val_C = model.predict(X_val_C)

print("\n=== Evaluation ===")
mae = mean_absolute_error(y_val_C, y_pred_val_C)
rmse = np.sqrt(mean_squared_error(y_val_C, y_pred_val_C))

print(f"Validation MAE: {mae:.4f}")
print(f"Validation RMSE: {rmse:.4f}")

print(f"\nExample predictions vs targets:")
for i in range(5, 10):
    print(f"  Pred: {y_pred_val_C[i]:.3f}, True: {y_val_C[i]:.3f}")

# Save the model
model_filename = f'/home/achmaxim/Research/charge_learning/qm9/ml/models/krr_model_{TARGET_ELEMENT}.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump({
        'model': model,
        'target_element': TARGET_ELEMENT,
        'hyperparameters': {
            'soap_r_cut': soap_r_cut,
            'soap_n_max': soap_n_max,
            'soap_l_max': soap_l_max,
            'krr_lambda': krr_lambda,
            'krr_sigma': krr_sigma,
            'krr_kernel': krr_kernel
        },
        'performance': {
            'val_mae': mae,
            'val_rmse': rmse
        },
        'training_stats': {
            'n_train_atoms': len(y_train_C),
            'n_val_atoms': len(y_val_C),
            'n_train_molecules': len(X_coords_train_filt),
            'n_val_molecules': len(X_coords_val_filt)
        }
    }, f)

print(f"\nModel saved to: {model_filename}")

# === TEST PREDICTIONS ===
print(f"\n=== Making predictions on test set ===")

# Filter test data for carbon atoms
test_filtered = filter_molecular_data_by_element(
    X_coords_test, X_elements_test, y_charges_test, n_atoms_test, TARGET_ELEMENT
)

print(f"Test data filtered: {len(test_filtered['coordinates'])} molecules containing {TARGET_ELEMENT}")

if len(test_filtered['coordinates']) > 0:
    # Convert to ASE atoms
    atoms_test = convert_to_ase_atoms_element_specific(
        test_filtered['coordinates'], test_filtered['elements'], TARGET_ELEMENT
    )

    # Calculate SOAP features for test set
    soap_test = calculate_soap_features_parallel(atoms_test, test_filtered['n_atoms'], n_jobs=32)
    print(f"Test SOAP calculation complete.")

    # Extract carbon-specific features and targets
    X_test_C, y_test_C = extract_element_features_and_targets(
        soap_test, test_filtered['elements'], test_filtered['charges'], test_filtered['n_atoms'], TARGET_ELEMENT
    )

    print(f"Test data: {X_test_C.shape} features -> {y_test_C.shape} charges")

    # Make predictions
    y_pred_test_C = model.predict(X_test_C)

    # Evaluate test performance
    test_mae = mean_absolute_error(y_test_C, y_pred_test_C)
    test_rmse = np.sqrt(mean_squared_error(y_test_C, y_pred_test_C))

    print(f"\nTest Set Evaluation:")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")

    # Save test predictions with molecular context
    test_predictions = {
        'element': TARGET_ELEMENT,
        'test_predictions': y_pred_test_C,
        'test_targets': y_test_C,
        'test_mae': test_mae,
        'test_rmse': test_rmse,
        'molecular_data': {
            'coordinates': test_filtered['coordinates'],
            'elements': test_filtered['elements'],
            'n_atoms': test_filtered['n_atoms']
        }
    }

    # Save test predictions
    test_pred_filename = f'/home/achmaxim/Research/charge_learning/qm9/ml/test_split_preds/test_predictions_{TARGET_ELEMENT}.pkl'
    os.makedirs(os.path.dirname(test_pred_filename), exist_ok=True)
    with open(test_pred_filename, 'wb') as f:
        pickle.dump(test_predictions, f)

    print(f"Test predictions saved to: {test_pred_filename}")

    # Clean up test data
    del atoms_test, soap_test, X_test_C, y_test_C, y_pred_test_C
    gc.collect()

print(f"\n{TARGET_ELEMENT}-based charge prediction model trained successfully!")
if use_full_splits:
    print(f"Dataset size: {len(X_coords_train_filt)} train + {len(X_coords_val_filt)} val molecules (containing {TARGET_ELEMENT})")
else:
    print(f"Dataset size: {subset_size} molecules")
print(f"SOAP parameters: r_cut={soap_r_cut}, n_max={soap_n_max}, l_max={soap_l_max}")
print(f"{TARGET_ELEMENT} atoms: {len(y_train_C)} train + {len(y_val_C)} val")

print(f"\n=== Creating {TARGET_ELEMENT}-specific Prediction Plot ===")
# Create true vs predicted scatter plot
plt.figure(figsize=(10, 8))

# Sample subset for plotting if too many points
n_plot = min(5000, len(y_val_C))
if len(y_val_C) > n_plot:
    plot_indices = np.random.choice(len(y_val_C), n_plot, replace=False)
    y_true_plot = y_val_C[plot_indices]
    y_pred_plot = y_pred_val_C[plot_indices]
else:
    y_true_plot = y_val_C
    y_pred_plot = y_pred_val_C

# Create scatter plot
plt.scatter(y_true_plot, y_pred_plot, alpha=0.4, s=10, edgecolors='none')

# Calculate data range for axis limits
min_val = min(np.min(y_true_plot), np.min(y_pred_plot))
max_val = max(np.max(y_true_plot), np.max(y_pred_plot))
margin = 0.05 * (max_val - min_val)  # 5% margin

# Perfect prediction line (extended to cover full plot range including margin)
line_min = min_val - margin
line_max = max_val + margin
plt.plot([line_min, line_max], [line_min, line_max], 'r--', linewidth=1, label='Perfect Prediction')

# Add labels and title
plt.xlabel(f'True {TARGET_ELEMENT} Charges', fontsize=12)
plt.ylabel(f'Predicted {TARGET_ELEMENT} Charges', fontsize=12)
plt.title(f'SOAP + KRR {TARGET_ELEMENT} Charge Prediction\nMAE: {mae:.4f}, RMSE: {rmse:.4f}', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)

# Make plot square with equal x and y axis scales
plt.xlim(line_min, line_max)
plt.ylim(line_min, line_max)
plt.gca().set_aspect('equal', adjustable='box')
plt.tight_layout()

# Save plot
if use_full_splits:
    plot_filename = f'/home/achmaxim/Research/charge_learning/qm9/ml/plots/predictions_{TARGET_ELEMENT}_full_splits.png'
else:
    plot_filename = f'/home/achmaxim/Research/charge_learning/qm9/ml/plots/predictions_{TARGET_ELEMENT}_subset_{subset_size}.png'
plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
print(f"Plot saved to: {plot_filename}")

plt.show()

print("\n=== Memory Cleanup ===")
# Clean up large variables to free memory
del soap_train, soap_val
del X_train_C, y_train_C, X_val_C, y_val_C
del atoms_train, atoms_val
del model, y_pred_val_C
# Clear matplotlib figure
plt.close('all')
# Force garbage collection
gc.collect()
print("Memory cleanup completed")