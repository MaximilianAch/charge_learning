#!/usr/bin/env python3
"""
Combine element-specific test predictions into molecular charges for DFTB+ input.

This script reads the element-specific test predictions saved by the training scripts
and combines them into complete molecular charge predictions that can be used as
initial charges for DFTB+ calculations.
"""
import numpy as np
import pickle
import sys
from pathlib import Path

# # Add the splits and dftb_inp_template directories to the path
sys.path.append('/home/achmaxim/Research/charge_learning/data/qm9/data_splits')

param_label = "mio" # DFTB calculation parameterization
param_label_ml = "DFT" # ML charges
# params = [['mio', '3ob'], ['3ob', 'mio'], ['mio', 'PTBP'], ['PTBP', 'mio'], ['3ob', 'PTBP'], ['PTBP', '3ob'], ['3ob', '3ob'], ['PTBP', 'PTBP'], ['mio', 'mio']]
# for param_label, param_label_ml in params:

from create_data_splits import get_split_data
if param_label_ml == 'DFT':
    from create_dftb_inp_fromDFTchgs import create_dftb_input
else:
    from create_dftb_inp import create_dftb_input


def load_element_predictions(param_label_ml):
    """
    Load element-specific test predictions.

    Args:
        param_label_ml: Directory containing element prediction files

    Returns:
        dict: Dictionary with element symbols as keys and prediction data as values
    """
    predictions_dir=f'/home/achmaxim/Research/charge_learning/data/qm9/test_split_preds/{param_label_ml}'
    predictions = {}
    predictions_path = Path(predictions_dir)

    for element in ['H', 'C', 'N', 'O']:
        pred_file = predictions_path / f'test_predictions_{element}.pkl'
        if pred_file.exists():
            with open(pred_file, 'rb') as f:
                predictions[element] = pickle.load(f)
                print(f"Loaded {element} predictions: {len(predictions[element]['test_predictions'])} atoms")
        else:
            print(f"Warning: Prediction file {pred_file} not found")

    return predictions


def create_molecular_mapping(test_data):
    """
    Create a mapping from molecular geometry to molecule index.

    Args:
        test_data: Test data dictionary

    Returns:
        dict: Mapping from (elements, coordinates) tuple to molecule index
    """
    X_coords_test = test_data['all_coordinates']
    X_elements_test = test_data['all_elements']
    n_atoms_test = test_data['n_atoms']

    molecule_map = {}

    for mol_idx in range(len(X_coords_test)):
        coords = X_coords_test[mol_idx]
        elements = X_elements_test[mol_idx]
        n_atoms = n_atoms_test[mol_idx]

        # Create a unique key for the molecule (elements + first few coordinates)
        elements_tuple = tuple(elements[:n_atoms])
        coords_key = tuple(coords[:n_atoms, 0])  # Use only x-coordinates for speed

        key = (elements_tuple, coords_key)
        molecule_map[key] = {
            'mol_idx': mol_idx,
            'full_coords': coords[:n_atoms],
            'elements': elements[:n_atoms],
            'n_atoms': n_atoms
        }

    return molecule_map


def combine_element_predictions(element_predictions, test_data):
    """
    Combine element-specific predictions into molecular charges.

    Args:
        element_predictions: Dictionary with element-specific predictions
        test_data: Original test data

    Returns:
        list: List of molecular prediction dictionaries
    """
    print("Creating molecular mapping...")
    molecule_map = create_molecular_mapping(test_data)

    print("Combining element predictions...")
    molecular_results = {}

    # Process each element's predictions
    for element, pred_data in element_predictions.items():
        print(f"Processing {element} predictions...")

        molecular_data = pred_data['molecular_data']
        predictions = pred_data['test_predictions']
        targets = pred_data['test_targets']

        pred_idx = 0  # Index into the predictions array

        for mol_idx, (coords, elements, n_atoms) in enumerate(zip(
            molecular_data['coordinates'],
            molecular_data['elements'],
            molecular_data['n_atoms']
        )):
            # Create key to find molecule in test data
            elements_tuple = tuple(elements[:n_atoms])
            coords_key = tuple(coords[:n_atoms, 0])
            key = (elements_tuple, coords_key)

            if key in molecule_map:
                mol_info = molecule_map[key]
                test_mol_idx = mol_info['mol_idx']

                # Initialize molecular result if not exists
                if test_mol_idx not in molecular_results:
                    molecular_results[test_mol_idx] = {
                        'mol_id': test_data['mol_ids'][test_mol_idx],
                        'coordinates': mol_info['full_coords'],
                        'elements': mol_info['elements'],
                        'n_atoms': mol_info['n_atoms'],
                        'predicted_charges': np.zeros(mol_info['n_atoms']),
                        'true_charges': test_data['all_charges'][test_mol_idx][:mol_info['n_atoms']],
                        'element_count': 0  # Count how many elements we've processed
                    }

                mol_result = molecular_results[test_mol_idx]

                # Add element-specific predictions to molecular charges
                for atom_idx, elem in enumerate(mol_result['elements']):
                    if elem == element:
                        if pred_idx < len(predictions):
                            mol_result['predicted_charges'][atom_idx] = predictions[pred_idx]
                            pred_idx += 1

                mol_result['element_count'] += 1

    # Filter molecules that have all elements predicted
    complete_results = []
    for mol_idx, result in molecular_results.items():
        # Count unique elements in molecule
        unique_elements = set(result['elements'])
        elements_with_predictions = set(element_predictions.keys())

        # Check if all elements in molecule have predictions
        if unique_elements.issubset(elements_with_predictions):
            complete_results.append(result)
        else:
            missing_elements = unique_elements - elements_with_predictions
            print(f"Skipping molecule {mol_idx}: missing predictions for {missing_elements}")

    print(f"Combined predictions for {len(complete_results)} complete molecules")
    return complete_results


def calculate_statistics(molecular_results):
    """
    Calculate prediction statistics.

    Args:
        molecular_results: List of molecular prediction results

    Returns:
        dict: Statistics dictionary
    """
    all_predicted = np.concatenate([result['predicted_charges'] for result in molecular_results])
    all_true = np.concatenate([result['true_charges'] for result in molecular_results])

    overall_mae = np.mean(np.abs(all_predicted - all_true))
    overall_rmse = np.sqrt(np.mean((all_predicted - all_true)**2))

    # Element-wise statistics
    element_stats = {}
    for element in ['H', 'C', 'N', 'O']:
        element_pred = []
        element_true = []

        for result in molecular_results:
            for i, elem in enumerate(result['elements']):
                if elem == element:
                    element_pred.append(result['predicted_charges'][i])
                    element_true.append(result['true_charges'][i])

        if element_pred:
            element_pred = np.array(element_pred)
            element_true = np.array(element_true)

            mae_elem = np.mean(np.abs(element_pred - element_true))
            rmse_elem = np.sqrt(np.mean((element_pred - element_true)**2))

            element_stats[element] = {
                'count': len(element_pred),
                'mae': mae_elem,
                'rmse': rmse_elem,
                'mean_predicted': np.mean(element_pred),
                'mean_true': np.mean(element_true)
            }

    return {
        'overall_mae': overall_mae,
        'overall_rmse': overall_rmse,
        'total_atoms': len(all_predicted),
        'total_molecules': len(molecular_results),
        'element_stats': element_stats
    }


def save_combined_predictions(molecular_results, param_label, param_label_ml, create_dftb_inputs=True):
    """
    Save combined molecular predictions.

    Args:
        molecular_results: List of molecular prediction results
        output_dir: Directory to save results
        create_dftb_inputs: Whether to create DFTB+ input files for all molecules
    """
    if param_label_ml == param_label:
        output_dir=f'/home/achmaxim/Research/charge_learning/data/qm9/calcs_chgml/calcs_{param_label}'
    else:
        output_dir=f'/home/achmaxim/Research/charge_learning/data/qm9/calcs_chgml/calcs_{param_label}_{param_label_ml}chg'
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save as pickle
    pickle_file = output_path / f'predictions_{param_label_ml}.pkl'
    with open(pickle_file, 'wb') as f:
        pickle.dump(molecular_results, f)
    print(f"Saved molecular predictions to {pickle_file}")

    # Save statistics
    stats = calculate_statistics(molecular_results)

    summary_file = output_path / 'prediction_summary.txt'
    with open(summary_file, 'w') as f:
        f.write("Combined Test Predictions Summary\n")
        f.write("=================================\n\n")
        f.write(f"Total molecules: {stats['total_molecules']}\n")
        f.write(f"Total atoms: {stats['total_atoms']}\n")
        f.write(f"Overall MAE: {stats['overall_mae']:.6f}\n")
        f.write(f"Overall RMSE: {stats['overall_rmse']:.6f}\n\n")

        f.write("Element-wise statistics:\n")
        for element, elem_stats in stats['element_stats'].items():
            f.write(f"  {element}: {elem_stats['count']} atoms, "
                f"MAE={elem_stats['mae']:.6f}, RMSE={elem_stats['rmse']:.6f}\n")
            f.write(f"     Mean predicted: {elem_stats['mean_predicted']:.6f}, "
                f"Mean true: {elem_stats['mean_true']:.6f}\n")

    print(f"Saved summary to {summary_file}")

    if create_dftb_inputs:
        # Create DFTB+ inputs for all molecules (production run)
        dftb_dir = output_path
        dftb_dir.mkdir(exist_ok=True)

        print(f"Creating DFTB+ inputs for {len(molecular_results)} molecules...")
        success_count = 0
        error_count = 0

        for i, mol_result in enumerate(molecular_results):
            try:
                calc_dir = create_dftb_input(mol_result, mol_result['predicted_charges'], dftb_dir)
                success_count += 1

                # Print progress every 100 molecules
                if (i + 1) % 100 == 0:
                    print(f"Created DFTB+ inputs for {i + 1}/{len(molecular_results)} molecules")

            except Exception as e:
                print(f"Error creating DFTB+ input for molecule {mol_result['mol_id']}: {e}")
                error_count += 1

        print(f"DFTB+ production setup complete:")
        print(f"  Success: {success_count} molecules")
        print(f"  Errors: {error_count} molecules")
        print(f"  Location: {dftb_dir}")

        # Create batch processing scripts
        create_batch_scripts(dftb_dir, molecular_results)

    return output_path, stats



def create_batch_scripts(dftb_dir, molecular_results):
    """
    Create batch processing scripts and molecule list for reference.

    Args:
        dftb_dir: Directory containing DFTB+ input files
        molecular_results: List of molecular prediction results
    """
    # Create molecule list for reference
    mol_list_file = dftb_dir / 'molecule_list.txt'
    with open(mol_list_file, 'w') as f:
        f.write("# Molecule ID -> Calculation Directory mapping\n")
        f.write("# Format: mol_id calc_dir n_atoms total_charge\n")
        for mol_result in molecular_results:
            mol_id = mol_result['mol_id']
            calc_dir = f"calc_{mol_id}"
            n_atoms = mol_result['n_atoms']
            total_charge = np.sum(mol_result['predicted_charges'])
            f.write(f"{mol_id:6d} {calc_dir:20s} {n_atoms:3d} {total_charge:10.6f}\n")

    print(f"Created batch processing files:")
    print(f"  Molecule list: {mol_list_file}")
    print(f"  Usage: python run_ml_dftb_parallel.py --dftb-dir {dftb_dir} --num-processes [N]")


def main():
    """Main function to combine predictions for production run."""
    import argparse

    parser = argparse.ArgumentParser(description='Combine ML predictions and prepare DFTB+ input files')
    parser.add_argument('--skip-input-generation', action='store_true',
                    help='Skip DFTB+ input generation (only combine predictions)')

    args = parser.parse_args()

    print("Loading element-specific test predictions...")
    element_predictions = load_element_predictions(param_label_ml)

    if not element_predictions:
        print("No element predictions found. Run training scripts first.")
        return

    print("Loading test data...")
    test_data = get_split_data('test', param_label=param_label, split_dir='100k_10k_10k_no_F')

    print("Combining element predictions into molecular charges...")
    molecular_results = combine_element_predictions(element_predictions, test_data)

    if not molecular_results:
        print("No complete molecular predictions generated.")
        return

    print("Saving combined predictions...")
    create_inputs = not args.skip_input_generation
    output_path, stats = save_combined_predictions(molecular_results, param_label, param_label_ml, create_dftb_inputs=create_inputs)

    print(f"\n=== Final Results ===")
    print(f"Successfully combined predictions for {stats['total_molecules']} molecules")
    print(f"Total atoms: {stats['total_atoms']}")
    print(f"Overall MAE: {stats['overall_mae']:.6f}")
    print(f"Overall RMSE: {stats['overall_rmse']:.6f}")
    print(f"Results saved to: {output_path}")

    if create_inputs:
        print(f"\nTo run DFTB+ calculations, use:")
        print(f"  python run_ml_dftb_parallel.py --dftb-dir {output_path}")


if __name__ == "__main__":
    main()