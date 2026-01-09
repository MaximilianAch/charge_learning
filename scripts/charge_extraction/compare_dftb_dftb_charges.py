#!/usr/bin/env python3
"""
Compare Mulliken charges from two different DFTB parameterizations for QM9 molecules.
Supports 3ob, mio, and PTBP parameterizations.
Only compares molecules where both parameterizations have completed calculations.

Usage:
    python compare_dftb_dftb_charges.py [param1] [param2]

    param1, param2: Choose from '3ob', 'mio', or 'PTBP' (default: 3ob vs mio)

Examples:
    python compare_dftb_dftb_charges.py 3ob mio
    python compare_dftb_dftb_charges.py 3ob PTBP
    python compare_dftb_dftb_charges.py mio PTBP
"""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy import stats
import sys



def convert_population_to_charge(populations, elements, method='dft'):
    """
    Convert Mulliken populations to net charges.

    For DFT: charge = Z - population (where Z is total electrons)
    For DFTB: charge = Z_valence - population (where Z_valence is valence electrons)

    Args:
        populations: array of electron populations
        elements: array of element symbols
        method: 'dft' or 'dftb'

    Returns:
        array of net charges
    """
    if method == 'dft':
        # DFT uses all electrons
        electron_count = {
            'H': 1,
            'C': 6,
            'N': 7,
            'O': 8,
            'F': 9
        }
    else:  # dftb
        # DFTB uses only valence electrons
        electron_count = {
            'H': 1,
            'C': 4,
            'N': 5,
            'O': 6,
            'F': 7
        }

    charges = np.zeros(len(populations))
    for i, (pop, elem) in enumerate(zip(populations, elements)):
        charges[i] = electron_count[elem] - pop

    return charges


def main():
    # Parse command-line arguments
    if len(sys.argv) == 3:
        label1 = sys.argv[1]
        label2 = sys.argv[2]
    elif len(sys.argv) == 1:
        # Default comparison
        label1 = "3ob"
        label2 = "mio"
    else:
        print("Usage: python compare_dftb_dftb_charges.py [param1] [param2]")
        print("Available parameterizations: 3ob, mio, PTBP")
        print("Example: python compare_dftb_dftb_charges.py 3ob PTBP")
        sys.exit(1)

    # Validate parameterization names
    valid_params = {'3ob', 'mio', 'PTBP'}
    if label1 not in valid_params or label2 not in valid_params:
        print(f"Error: Invalid parameterization. Choose from: {', '.join(valid_params)}")
        sys.exit(1)

    if label1 == label2:
        print("Error: Cannot compare a parameterization with itself.")
        sys.exit(1)

    # Paths
    base_dir = "/home/achmaxim/Research/charge_learning/scripts/charge_extraction"
    param_files = {
        '3ob': f"{base_dir}/npzs/qm9_charges_dataset_3ob.npz",
        'mio': f"{base_dir}/npzs/qm9_charges_dataset_mio.npz",
        'PTBP': f"{base_dir}/npzs/qm9_charges_dataset_PTBP.npz"
    }

    dftb1_file = param_files[label1]
    dftb2_file = param_files[label2]
    output_dir = Path(base_dir)

    print(f"\n{'='*60}")
    print(f"Comparing {label1.upper()} vs {label2.upper()} parameterizations")
    print(f"{'='*60}\n")

    print(f"Loading {label1} charges dataset...")
    data1 = np.load(dftb1_file, allow_pickle=True)

    print(f"Loading {label2} charges dataset...")
    data2 = np.load(dftb2_file, allow_pickle=True)

    mol_ids1 = data1['mol_ids']
    charges1 = data1['all_charges']
    elements1 = data1['all_elements']

    mol_ids2 = data2['mol_ids']
    charges2 = data2['all_charges']
    elements2 = data2['all_elements']

    print(f"\nLoaded {len(mol_ids1)} molecules from {label1}")
    print(f"Loaded {len(mol_ids2)} molecules from {label2}")

    # Find overlapping molecules
    print("\nFinding molecules present in both datasets...")
    mol_ids1_set = set(mol_ids1)
    mol_ids2_set = set(mol_ids2)
    common_mol_ids = sorted(mol_ids1_set.intersection(mol_ids2_set))

    print(f"Found {len(common_mol_ids)} molecules with both parameterizations")

    if len(common_mol_ids) == 0:
        print("No overlapping data found!")
        return

    # Create mapping from mol_id to index for faster lookup
    mol_id_to_idx1 = {mol_id: idx for idx, mol_id in enumerate(mol_ids1)}
    mol_id_to_idx2 = {mol_id: idx for idx, mol_id in enumerate(mol_ids2)}

    # Collect matched charges
    charges1_list = []
    charges2_list = []
    elements_list = []
    mol_ids_matched = []

    for mol_id in common_mol_ids:
        idx1 = mol_id_to_idx1[mol_id]
        idx2 = mol_id_to_idx2[mol_id]

        elem1 = elements1[idx1]
        elem2 = elements2[idx2]
        chg1 = convert_population_to_charge(charges1[idx1], elem1, method='dftb')
        chg2 = convert_population_to_charge(charges2[idx2], elem2, method='dftb')

        # Verify same number of atoms
        if len(chg1) != len(chg2):
            print(f"Warning: Molecule {mol_id} has different number of atoms in {label1} ({len(chg1)}) and {label2} ({len(chg2)})")
            continue

        # Verify same elements
        if not np.array_equal(elem1, elem2):
            print(f"Warning: Molecule {mol_id} has different elements in {label1} and {label2}")
            continue

        charges1_list.append(chg1)
        charges2_list.append(chg2)
        elements_list.append(elem1)
        mol_ids_matched.append(mol_id)

    print(f"Successfully matched {len(mol_ids_matched)} molecules")

    # Flatten for statistics
    charges1_flat = np.concatenate(charges1_list)
    charges2_flat = np.concatenate(charges2_list)
    elements_flat = np.concatenate(elements_list)

    # Compute statistics
    print("\n" + "="*60)
    print(f"CHARGE COMPARISON: {label1.upper()} vs {label2.upper()}")
    print("="*60)

    # Per-atom charge differences
    diff = charges1_flat - charges2_flat
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff**2))
    max_error = np.max(np.abs(diff))
    correlation = np.corrcoef(charges1_flat, charges2_flat)[0, 1]

    # Overall linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(charges2_flat, charges1_flat)

    print(f"\nPer-atom charge comparison:")
    print(f"  Number of atoms: {len(charges1_flat)}")
    print(f"  MAE:  {mae:.6f} e")
    print(f"  RMSE: {rmse:.6f} e")
    print(f"  Max error: {max_error:.6f} e")
    print(f"  Correlation: {correlation:.6f}")
    print(f"\n  {label1} charges - Mean: {np.mean(charges1_flat):.6f}, Std: {np.std(charges1_flat):.6f}")
    print(f"  {label2} charges - Mean: {np.mean(charges2_flat):.6f}, Std: {np.std(charges2_flat):.6f}")

    # Per-molecule statistics
    mol_errors = []
    for chg1, chg2 in zip(charges1_list, charges2_list):
        mol_mae = np.mean(np.abs(chg1 - chg2))
        mol_errors.append(mol_mae)

    mol_errors = np.array(mol_errors)
    print(f"\nPer-molecule MAE statistics:")
    print(f"  Mean: {np.mean(mol_errors):.6f} e")
    print(f"  Median: {np.median(mol_errors):.6f} e")
    print(f"  Std: {np.std(mol_errors):.6f} e")
    print(f"  Min: {np.min(mol_errors):.6f} e")
    print(f"  Max: {np.max(mol_errors):.6f} e")

    # Per-element statistics
    print("\n" + "="*60)
    print("PER-ELEMENT CHARGE COMPARISON")
    print("="*60)

    unique_elements = np.unique(elements_flat)
    element_stats = {}

    for elem in sorted(unique_elements):
        mask = elements_flat == elem
        chg1_elem = charges1_flat[mask]
        chg2_elem = charges2_flat[mask]
        diff_elem = chg1_elem - chg2_elem

        mae_elem = np.mean(np.abs(diff_elem))
        rmse_elem = np.sqrt(np.mean(diff_elem**2))
        corr_elem = np.corrcoef(chg1_elem, chg2_elem)[0, 1]

        element_stats[elem] = {
            'count': len(chg1_elem),
            'charges1': chg1_elem,
            'charges2': chg2_elem,
            'diff': diff_elem,
            'mae': mae_elem,
            'rmse': rmse_elem,
            'correlation': corr_elem,
            'mean1': np.mean(chg1_elem),
            'std1': np.std(chg1_elem),
            'mean2': np.mean(chg2_elem),
            'std2': np.std(chg2_elem)
        }

        print(f"\n{elem}:")
        print(f"  Count: {len(chg1_elem)}")
        print(f"  MAE:  {mae_elem:.6f} e")
        print(f"  RMSE: {rmse_elem:.6f} e")
        print(f"  Correlation: {corr_elem:.6f}")
        print(f"  {label1} - Mean: {np.mean(chg1_elem):.6f}, Std: {np.std(chg1_elem):.6f}")
        print(f"  {label2} - Mean: {np.mean(chg2_elem):.6f}, Std: {np.std(chg2_elem):.6f}")

    # Create per-element visualizations
    print("\nGenerating per-element comparison plots...")

    # Define colors for each element
    element_colors = {'H': 'lightblue', 'C': 'gray', 'N': 'blue', 'O': 'red', 'F': 'green'}

    # Create a 2x2 grid for each element (scatter + error distribution)
    n_elements = len(element_stats)
    fig, axes = plt.subplots(n_elements, 2, figsize=(20, 8*n_elements))

    # Handle case of single element
    if n_elements == 1:
        axes = axes.reshape(1, -1)

    for idx, elem in enumerate(sorted(element_stats.keys())):
        stats_elem = element_stats[elem]
        chg1_elem = stats_elem['charges1']
        chg2_elem = stats_elem['charges2']
        diff_elem = stats_elem['diff']
        color = element_colors.get(elem, 'gray')

        # Scatter plot
        ax = axes[idx, 0]
        ax.scatter(chg2_elem, chg1_elem, alpha=0.3, s=2, color=color, edgecolors='none')

        # Set axis limits with padding based on data range
        # Use same scale for both axes so diagonal line is at 45 degrees
        chg2_min, chg2_max = chg2_elem.min(), chg2_elem.max()
        chg1_min, chg1_max = chg1_elem.min(), chg1_elem.max()

        # Find overall min and max across both dimensions
        overall_min = min(chg2_min, chg1_min)
        overall_max = max(chg2_max, chg1_max)
        overall_range = overall_max - overall_min

        # Add 5% padding on each side
        padding = overall_range * 0.05 if overall_range > 0 else 0.1

        axis_min = overall_min - padding
        axis_max = overall_max + padding

        # Add diagonal line
        ax.plot([axis_min, axis_max], [axis_min, axis_max], 'r--', lw=1, label='y=x')

        # Linear regression
        # slope_elem, intercept_elem, r_elem, _, _ = stats.linregress(chg2_elem, chg1_elem)
        # x_fit = np.array([axis_min, axis_max])
        # y_fit = slope_elem * x_fit + intercept_elem
        # ax.plot(x_fit, y_fit, 'k-', lw=2, alpha=0.7, label=f'Linear fit (R²={r_elem**2:.4f})')

        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel(f'{label2} Charge (e)', fontsize=11)
        ax.set_ylabel(f'{label1} Charge (e)', fontsize=11)
        ax.set_title(f'{elem} - {label1} vs {label2} (N={stats_elem["count"]})', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Add text with statistics
        textstr = f'MAE: {stats_elem["mae"]:.4f} e\nRMSE: {stats_elem["rmse"]:.4f} e\nR: {stats_elem["correlation"]:.4f}'
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # Error distribution
        ax = axes[idx, 1]
        ax.hist(diff_elem, bins=60, edgecolor='black', alpha=0.7, color=color)
        ax.axvline(np.mean(diff_elem), color='black', linestyle='--', linewidth=2, label=f'Mean: {np.mean(diff_elem):.3f}')
        ax.set_xlabel(f'Difference ({label1} - {label2}) (e)', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'{elem} - Deviation', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

        textstr = f'Mean: {np.mean(diff_elem):.4f}\nStd: {np.std(diff_elem):.4f}'
        ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    plot_file = output_dir / f"plots/dftb_{label1}_vs_{label2}_comparison_by_element.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Saved per-element comparison plot to: {plot_file}")

    # Create summary plot showing all elements together
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # 1. All elements scatter plot with different colors
    ax = axes[0, 0]
    for elem in sorted(element_stats.keys()):
        stats_elem = element_stats[elem]
        color = element_colors.get(elem, 'gray')
        ax.scatter(stats_elem['charges2'], stats_elem['charges1'], alpha=0.3, s=2,
                  color=color, label=f'{elem} (N={stats_elem["count"]})', edgecolors='none')

    # Set axis limits with padding
    # Use same scale for both axes so diagonal line is at 45 degrees
    chg2_min, chg2_max = charges2_flat.min(), charges2_flat.max()
    chg1_min, chg1_max = charges1_flat.min(), charges1_flat.max()

    # Find overall min and max across both dimensions
    overall_min = min(chg2_min, chg1_min)
    overall_max = max(chg2_max, chg1_max)
    overall_range = overall_max - overall_min

    # Add 5% padding on each side
    padding = overall_range * 0.05

    axis_min = overall_min - padding
    axis_max = overall_max + padding

    # Add diagonal line
    ax.plot([axis_min, axis_max], [axis_min, axis_max], 'k--', lw=2, label='y=x', alpha=0.5)

    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel(f'{label2} Charge (e)', fontsize=12)
    ax.set_ylabel(f'{label1} Charge (e)', fontsize=12)
    ax.set_title(f'{label1} vs {label2} Charges - All Elements', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3)

    # 2. Error distribution by element
    ax = axes[0, 1]
    for elem in sorted(element_stats.keys()):
        stats_elem = element_stats[elem]
        color = element_colors.get(elem, 'gray')
        ax.hist(stats_elem['diff'], bins=50, alpha=0.5, label=elem, color=color, edgecolor='black', linewidth=0.5)
    ax.set_xlabel(f'Difference ({label1} - {label2}) (e)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Deviation by Element', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    # 3. Per-element MAE comparison
    ax = axes[1, 0]
    elements_sorted = sorted(element_stats.keys())
    maes = [element_stats[elem]['mae'] for elem in elements_sorted]
    colors_list = [element_colors.get(elem, 'gray') for elem in elements_sorted]

    bars = ax.bar(elements_sorted, maes, color=colors_list, edgecolor='black', linewidth=1.5)
    ax.set_xlabel('Element', fontsize=12)
    ax.set_ylabel('MAE (e)', fontsize=12)
    ax.set_title('Mean Absolute Error by Element', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # Add values on top of bars
    for bar, mae_val in zip(bars, maes):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mae_val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 4. Correlation by element
    ax = axes[1, 1]
    correlations = [element_stats[elem]['correlation'] for elem in elements_sorted]

    bars = ax.bar(elements_sorted, correlations, color=colors_list, edgecolor='black', linewidth=1.5)
    ax.set_xlabel('Element', fontsize=12)
    ax.set_ylabel('Correlation Coefficient', fontsize=12)
    ax.set_title('Correlation by Element', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3, axis='y')

    # Add values on top of bars
    for bar, corr in zip(bars, correlations):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{corr:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()

    summary_plot_file = output_dir / f"plots/dftb_{label1}_vs_{label2}_comparison_summary.png"
    plt.savefig(summary_plot_file, dpi=300, bbox_inches='tight')
    print(f"Saved summary comparison plot to: {summary_plot_file}")

    # Save numerical comparison data
    comparison_file = output_dir / f"npzs/dftb_{label1}_vs_{label2}_comparison_data.npz"
    np.savez_compressed(comparison_file,
                       mol_ids=np.array(mol_ids_matched),
                       charges_3ob=np.array(charges1_list, dtype=object),
                       charges_mio=np.array(charges2_list, dtype=object),
                       elements=np.array(elements_list, dtype=object),
                       per_molecule_mae=mol_errors,
                       element_stats=element_stats)

    print(f"Saved comparison data to: {comparison_file}")

    # Save text summary
    summary_file = output_dir / f"comparison_txts/dftb_{label1}_vs_{label2}_comparison_summary.txt"
    with open(summary_file, 'w') as f:
        f.write(f"{label1.upper()} vs {label2.upper()} DFTB Charge Comparison\n")
        f.write("="*60 + "\n\n")
        f.write(f"Number of molecules compared: {len(mol_ids_matched)}\n")
        f.write(f"Total number of atoms: {len(charges1_flat)}\n\n")

        f.write("OVERALL STATISTICS\n")
        f.write("-"*60 + "\n\n")
        f.write("Per-atom statistics:\n")
        f.write(f"  MAE:  {mae:.6f} e\n")
        f.write(f"  RMSE: {rmse:.6f} e\n")
        f.write(f"  Max error: {max_error:.6f} e\n")
        f.write(f"  Correlation: {correlation:.6f}\n")
        f.write(f"  Mean error: {np.mean(diff):.6f} e\n")
        f.write(f"  Std error: {np.std(diff):.6f} e\n\n")
        f.write(f"{label1} charges - Mean: {np.mean(charges1_flat):.6f}, Std: {np.std(charges1_flat):.6f}\n")
        f.write(f"{label2} charges - Mean: {np.mean(charges2_flat):.6f}, Std: {np.std(charges2_flat):.6f}\n\n")
        f.write("Per-molecule MAE statistics:\n")
        f.write(f"  Mean: {np.mean(mol_errors):.6f} e\n")
        f.write(f"  Median: {np.median(mol_errors):.6f} e\n")
        f.write(f"  Std: {np.std(mol_errors):.6f} e\n")
        f.write(f"  Min: {np.min(mol_errors):.6f} e\n")
        f.write(f"  Max: {np.max(mol_errors):.6f} e\n\n")
        f.write(f"Linear regression ({label1} = slope * {label2} + intercept):\n")
        f.write(f"  Slope: {slope:.6f}\n")
        f.write(f"  Intercept: {intercept:.6f}\n")
        f.write(f"  R²: {r_value**2:.6f}\n\n")

        f.write("\nPER-ELEMENT STATISTICS\n")
        f.write("-"*60 + "\n\n")
        for elem in sorted(element_stats.keys()):
            stats_elem = element_stats[elem]
            f.write(f"{elem}:\n")
            f.write(f"  Number of atoms: {stats_elem['count']}\n")
            f.write(f"  MAE:  {stats_elem['mae']:.6f} e\n")
            f.write(f"  RMSE: {stats_elem['rmse']:.6f} e\n")
            f.write(f"  Correlation: {stats_elem['correlation']:.6f}\n")
            f.write(f"  {label1} charges - Mean: {stats_elem['mean1']:.6f}, Std: {stats_elem['std1']:.6f}\n")
            f.write(f"  {label2} charges - Mean: {stats_elem['mean2']:.6f}, Std: {stats_elem['std2']:.6f}\n")
            f.write(f"  Mean error: {np.mean(stats_elem['diff']):.6f} e\n")
            f.write(f"  Std error: {np.std(stats_elem['diff']):.6f} e\n")

            # Linear regression for each element
            slope_elem, intercept_elem, r_elem, _, _ = stats.linregress(stats_elem['charges2'], stats_elem['charges1'])
            f.write(f"  Linear fit: slope={slope_elem:.6f}, intercept={intercept_elem:.6f}, R²={r_elem**2:.6f}\n")
            f.write("\n")

    print(f"Saved summary to: {summary_file}")
    print("\nComparison complete!")


if __name__ == "__main__":
    main()
