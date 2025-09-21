#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from krr import CustomKernelRidge
from ase import Atoms
from dscribe.descriptors import SOAP

# Hyperparameters
seed = 42
subset_size = 1000

# SOAP parameters
soap_r_cut = 4.0
soap_n_max = 8
soap_l_max = 6

# KRR parameters
krr_lambda = 1e-3    # regularization parameter
krr_sigma = 1e-6     # RBF kernel sigma parameter
krr_kernel = 'rbf'   # kernel type: 'rbf' or 'linear'

print(f"Hyperparameters:")
print(f"  Dataset size: {subset_size}")
print(f"  SOAP: r_cut={soap_r_cut}, n_max={soap_n_max}, l_max={soap_l_max}")
print(f"  KRR: lambda={krr_lambda}, sigma={krr_sigma}, kernel={krr_kernel}")

# Load the dataset
print("\nLoading dataset...")
data = np.load('/home/achmaxim/Research/charge_learning/qm9/data_processing/qm9_charges_dataset.npz', allow_pickle=True)

# Use subset that fits in available memory (~112 GB available)
# Previous run: 133k molecules used 118 GB, so ~0.88 GB per 1k molecules
# Safe target: use ~100 GB, so about 110k molecules
print(f"Using subset of {subset_size} molecules for proof of concept")

# Get variable-length arrays (no padding)
X_coords = data['all_coordinates'][:subset_size]
X_elements = data['all_elements'][:subset_size]
y_charges = data['all_charges'][:subset_size]
n_atoms = data['n_atoms'][:subset_size]

print(f"Dataset: {len(X_coords)} molecules")

# Split into train/val/test (70/15/15)
indices = np.arange(len(X_coords))
train_idx, temp_idx = train_test_split(indices, test_size=0.3, random_state=seed)
val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=seed)

print(f"\nSplit sizes:")
print(f"Train: {len(train_idx)} ({100*len(train_idx)/len(indices):.0f}%)")
print(f"Val:   {len(val_idx)} ({100*len(val_idx)/len(indices):.0f}%)")
print(f"Test:  {len(test_idx)} ({100*len(test_idx)/len(indices):.0f}%)")

# Create train/val/test data
X_coords_train, X_coords_val, X_coords_test = X_coords[train_idx], X_coords[val_idx], X_coords[test_idx]
X_elements_train, X_elements_val, X_elements_test = X_elements[train_idx], X_elements[val_idx], X_elements[test_idx]
y_charges_train, y_charges_val, y_charges_test = y_charges[train_idx], y_charges[val_idx], y_charges[test_idx]
n_atoms_train, n_atoms_val, n_atoms_test = n_atoms[train_idx], n_atoms[val_idx], n_atoms[test_idx]

def convert_to_ase_atoms(coords, elements):
    """Convert coordinates and elements to ASE Atoms objects using nuclear charges"""
    atoms_list = []
    element_to_atomic_number = {'C': 6, 'F': 9, 'H': 1, 'N': 7, 'O': 8}

    for coord, elem in zip(coords, elements):
        # Convert element symbols to atomic numbers (nuclear charges)
        atomic_numbers = [element_to_atomic_number[e] for e in elem]
        atoms = Atoms(numbers=atomic_numbers, positions=coord)
        atoms_list.append(atoms)

    return atoms_list

def calculate_soap_features_parallel(atoms_list, n_atoms_list, n_jobs=-1):
    """Calculate SOAP descriptors using parallel processing"""
    print("Setting up SOAP descriptor...")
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
    all_features = soap_desc.create(valid_atoms, centers_list, n_jobs=n_jobs)

    return all_features

print("\n=== Converting to ASE Atoms objects ===")
# Convert training data to ASE Atoms
atoms_train = convert_to_ase_atoms(X_coords_train, X_elements_train)
atoms_val = convert_to_ase_atoms(X_coords_val, X_elements_val)

print("\n=== Calculating SOAP features ===")
# Calculate SOAP features using parallel processing
soap_train = calculate_soap_features_parallel(atoms_train, n_atoms_train, n_jobs=4)
soap_val = calculate_soap_features_parallel(atoms_val, n_atoms_val, n_jobs=4)

print("\n=== Preparing training data ===")
# Flatten features and targets for ML (atom-wise prediction)
X_train_flat = np.vstack(soap_train)
y_train_flat = np.concatenate([charges[:n] for charges, n in zip(y_charges_train, n_atoms_train)])

X_val_flat = np.vstack(soap_val)
y_val_flat = np.concatenate([charges[:n] for charges, n in zip(y_charges_val, n_atoms_val)])

print(f"Training data: {X_train_flat.shape} features -> {y_train_flat.shape} charges")
print(f"Validation data: {X_val_flat.shape} features -> {y_val_flat.shape} charges")

print("\n=== Training Custom Kernel Ridge Regression model ===")
# Train Custom Kernel Ridge model with explicit Cholesky decomposition
model = CustomKernelRidge(lambda_reg=krr_lambda, kernel=krr_kernel, sigma=krr_sigma)
print("Fitting model using custom Cholesky implementation...")
model.fit(X_train_flat, y_train_flat)

print("\n=== Making predictions ===")
y_pred_val = model.predict(X_val_flat)

print("\n=== Evaluation ===")
mae = mean_absolute_error(y_val_flat, y_pred_val)
rmse = np.sqrt(mean_squared_error(y_val_flat, y_pred_val))

print(f"Validation MAE: {mae:.4f}")
print(f"Validation RMSE: {rmse:.4f}")

print(f"\nExample predictions vs targets:")
for i in range(10):
    print(f"  Pred: {y_pred_val[i]:.3f}, True: {y_val_flat[i]:.3f}")

print("\nSOAP-based charge prediction model trained successfully!")
print(f"Dataset size: {subset_size} molecules")
print(f"SOAP parameters: r_cut={soap_r_cut}, n_max={soap_n_max}, l_max={soap_l_max}")

print("\n=== Creating Prediction Plot ===")
# Create true vs predicted scatter plot
plt.figure(figsize=(10, 8))

# Sample subset for plotting if too many points
n_plot = min(5000, len(y_val_flat))
if len(y_val_flat) > n_plot:
    plot_indices = np.random.choice(len(y_val_flat), n_plot, replace=False)
    y_true_plot = y_val_flat[plot_indices]
    y_pred_plot = y_pred_val[plot_indices]
else:
    y_true_plot = y_val_flat
    y_pred_plot = y_pred_val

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
plt.xlabel('True Charges', fontsize=12)
plt.ylabel('Predicted Charges', fontsize=12)
plt.title(f'SOAP + KRR Charge Prediction\nMAE: {mae:.4f}, RMSE: {rmse:.4f}', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)

# Make plot square with equal x and y axis scales
plt.xlim(line_min, line_max)
plt.ylim(line_min, line_max)
plt.gca().set_aspect('equal', adjustable='box')
plt.tight_layout()

# Save plot
plot_filename = f'/home/achmaxim/Research/charge_learning/qm9/ml/predictions.png'
plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
print(f"Plot saved to: {plot_filename}")

plt.show()