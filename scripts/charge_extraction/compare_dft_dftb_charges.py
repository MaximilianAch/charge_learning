#!/usr/bin/env python3
"""
Compare Mulliken charges from DFT (FHI-aims) and DFTB calculations for QM9 molecules.
Only compares molecules where both DFT and DFTB calculations are available.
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
    if len(sys.argv) > 1:
        param_label = sys.argv[1]
    elif len(sys.argv) == 1:
        # Default parameterization
        param_label = "3ob"
    else:
        print("Usage: python compare_dftb_dftb_charges.py [param1] [param2]")
        print("Available parameterizations: 3ob, mio, PTBP")
        print("Example: python compare_dftb_dftb_charges.py 3ob PTBP")
        sys.exit(1)

    # Validate parameterization names
    valid_params = {'3ob', 'mio', 'PTBP'}
    if param_label not in valid_params:
        print(f"Error: Invalid parameterization. Choose from: {', '.join(valid_params)}")
        sys.exit(1)

    # Paths
    base_dir = "/home/achmaxim/Research/charge_learning/scripts/charge_extraction"
    param_files = {
        '3ob': f"{base_dir}/npzs/qm9_charges_dataset_3ob.npz",
        'mio': f"{base_dir}/npzs/qm9_charges_dataset_mio.npz",
        'PTBP': f"{base_dir}/npzs/qm9_charges_dataset_PTBP.npz"
    }

    dftb_data_file = param_files[param_label]
    dft_data_file = "/home/achmaxim/Research/charge_learning/scripts/charge_extraction/npzs/qm9_dft_charges_dataset.npz"
    output_dir = Path("/home/achmaxim/Research/charge_learning/scripts/charge_extraction")

    print("Loading DFTB charges dataset...")
    dftb_data = np.load(dftb_data_file, allow_pickle=True)

    dftb_mol_ids = dftb_data['mol_ids']
    dftb_charges = dftb_data['all_charges']
    dftb_elements = dftb_data['all_elements']

    print(f"Loaded {len(dftb_mol_ids)} DFTB calculations")

    print("Loading DFT charges dataset...")
    dft_data = np.load(dft_data_file, allow_pickle=True)

    dft_mol_ids = dft_data['mol_ids']
    dft_charges = dft_data['all_charges']
    dft_elements = dft_data['all_elements']

    print(f"Loaded {len(dft_mol_ids)} DFT calculations")

    # Find overlapping molecules
    print("\nFinding molecules present in both datasets...")
    dftb_mol_ids_set = set(dftb_mol_ids)
    dft_mol_ids_set = set(dft_mol_ids)
    common_mol_ids = sorted(dftb_mol_ids_set.intersection(dft_mol_ids_set))

    print(f"Found {len(common_mol_ids)} molecules with both DFT and DFTB data")

    if len(common_mol_ids) == 0:
        print("No overlapping data found!")
        return

    # Create mapping from mol_id to index for faster lookup
    dftb_mol_id_to_idx = {mol_id: idx for idx, mol_id in enumerate(dftb_mol_ids)}
    dft_mol_id_to_idx = {mol_id: idx for idx, mol_id in enumerate(dft_mol_ids)}

    # Collect matched charges with element information
    dft_charges_list = []
    dftb_charges_list = []
    elements_list = []
    mol_ids_matched = []

    for mol_id in common_mol_ids:
        dftb_idx = dftb_mol_id_to_idx[mol_id]
        dft_idx = dft_mol_id_to_idx[mol_id]

        dft_chg = dft_charges[dft_idx]
        dftb_pop = dftb_charges[dftb_idx]  # These are actually populations from DFTB
        dft_elem = dft_elements[dft_idx]
        dftb_elem = dftb_elements[dftb_idx]

        # Verify same number of atoms
        if len(dft_chg) != len(dftb_pop):
            print(f"Warning: Molecule {mol_id} has different number of atoms in DFT ({len(dft_chg)}) and DFTB ({len(dftb_pop)})")
            continue

        # Verify same elements
        if not np.array_equal(dft_elem, dftb_elem):
            print(f"Warning: Molecule {mol_id} has different elements in DFT and DFTB")
            continue

        # Convert DFTB populations to net charges
        dftb_chg = convert_population_to_charge(dftb_pop, dftb_elem, method='dftb')

        dft_charges_list.append(dft_chg)
        dftb_charges_list.append(dftb_chg)
        elements_list.append(dft_elem)
        mol_ids_matched.append(mol_id)

    print(f"Successfully matched {len(mol_ids_matched)} molecules")

    # Flatten for statistics and create element arrays
    dft_flat = np.concatenate(dft_charges_list)
    dftb_flat = np.concatenate(dftb_charges_list)
    elements_flat = np.concatenate(elements_list)

    # Compute statistics
    print("\n" + "="*60)
    print("CHARGE COMPARISON STATISTICS")
    print("="*60)

    # Per-atom charge differences
    diff = dft_flat - dftb_flat
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff**2))
    max_error = np.max(np.abs(diff))
    correlation = np.corrcoef(dft_flat, dftb_flat)[0, 1]

    # Overall linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(dftb_flat, dft_flat)

    print(f"\nPer-atom charge comparison:")
    print(f"  Number of atoms: {len(dft_flat)}")
    print(f"  MAE:  {mae:.6f} e")
    print(f"  RMSE: {rmse:.6f} e")
    print(f"  Max error: {max_error:.6f} e")
    print(f"  Correlation: {correlation:.6f}")
    print(f"\n  DFT charges  - Mean: {np.mean(dft_flat):.6f}, Std: {np.std(dft_flat):.6f}")
    print(f"  DFTB charges - Mean: {np.mean(dftb_flat):.6f}, Std: {np.std(dftb_flat):.6f}")

    # Per-molecule statistics
    mol_errors = []
    for dft_chg, dftb_chg in zip(dft_charges_list, dftb_charges_list):
        mol_mae = np.mean(np.abs(dft_chg - dftb_chg))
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
        dft_elem = dft_flat[mask]
        dftb_elem = dftb_flat[mask]
        diff_elem = dft_elem - dftb_elem

        mae_elem = np.mean(np.abs(diff_elem))
        rmse_elem = np.sqrt(np.mean(diff_elem**2))
        corr_elem = np.corrcoef(dft_elem, dftb_elem)[0, 1]

        element_stats[elem] = {
            'count': len(dft_elem),
            'dft': dft_elem,
            'dftb': dftb_elem,
            'diff': diff_elem,
            'mae': mae_elem,
            'rmse': rmse_elem,
            'correlation': corr_elem,
            'dft_mean': np.mean(dft_elem),
            'dft_std': np.std(dft_elem),
            'dftb_mean': np.mean(dftb_elem),
            'dftb_std': np.std(dftb_elem)
        }

        print(f"\n{elem}:")
        print(f"  Count: {len(dft_elem)}")
        print(f"  MAE:  {mae_elem:.6f} e")
        print(f"  RMSE: {rmse_elem:.6f} e")
        print(f"  Correlation: {corr_elem:.6f}")
        print(f"  DFT  - Mean: {np.mean(dft_elem):.6f}, Std: {np.std(dft_elem):.6f}")
        print(f"  DFTB - Mean: {np.mean(dftb_elem):.6f}, Std: {np.std(dftb_elem):.6f}")

    # Create per-element visualizations
    print("\nGenerating per-element comparison plots...")

    # Define colors for each element
    element_colors = {'H': 'lightblue', 'C': 'gray', 'N': 'blue', 'O': 'red', 'F': 'green'}

    # Create a 2x2 grid for each element (scatter + error distribution)
    n_elements = len(element_stats)
    fig, axes = plt.subplots(n_elements, 2, figsize=(14, 4*n_elements))

    # Handle case of single element
    if n_elements == 1:
        axes = axes.reshape(1, -1)

    for idx, elem in enumerate(sorted(element_stats.keys())):
        stats_elem = element_stats[elem]
        dft_elem = stats_elem['dft']
        dftb_elem = stats_elem['dftb']
        diff_elem = stats_elem['diff']
        color = element_colors.get(elem, 'gray')

        # Scatter plot
        ax = axes[idx, 0]
        ax.scatter(dftb_elem, dft_elem, alpha=0.3, s=2, color=color, edgecolors='none')

        # Set axis limits with padding based on data range
        # Use same scale for both axes so diagonal line is at 45 degrees
        dftb_min, dftb_max = dftb_elem.min(), dftb_elem.max()
        dft_min, dft_max = dft_elem.min(), dft_elem.max()

        # Find overall min and max across both dimensions
        overall_min = min(dftb_min, dft_min)
        overall_max = max(dftb_max, dft_max)
        overall_range = overall_max - overall_min

        # Add 5% padding on each side
        padding = overall_range * 0.05 if overall_range > 0 else 0.1

        axis_min = overall_min - padding
        axis_max = overall_max + padding

        # Add diagonal line
        ax.plot([axis_min, axis_max], [axis_min, axis_max], 'r--', lw=1, label='y=x', alpha=0.5)

        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
        ax.set_aspect('equal', adjustable='box')

        # Linear regression
        # slope_elem, intercept_elem, r_elem, _, _ = stats.linregress(dftb_elem, dft_elem)
        # x_fit = np.array([axis_min, axis_max])
        # y_fit = slope_elem * x_fit + intercept_elem
        # ax.plot(x_fit, y_fit, 'k-', lw=2, alpha=0.7, label=f'Linear fit (R²={r_elem**2:.4f})')
        ax.set_xlabel('DFTB Charge (e)', fontsize=11)
        ax.set_ylabel('DFT Charge (e)', fontsize=11)
        ax.set_title(f'{elem} - DFT vs DFTB ({param_label}, N={stats_elem["count"]})', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Add text with statistics
        textstr = f'MAE: {stats_elem["mae"]:.4f} e\nRMSE: {stats_elem["rmse"]:.4f} e\nR: {stats_elem["correlation"]:.4f}'
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # Error distribution
        ax = axes[idx, 1]
        ax.hist(diff_elem, bins=60, edgecolor='black', alpha=0.7, color=color)
        ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero error')
        ax.axvline(np.mean(diff_elem), color='black', linestyle='--', linewidth=2, label=f'Mean: {np.mean(diff_elem):.3f}')
        ax.set_xlabel('Difference (DFT - DFTB) (e)', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'{elem} - Deviation ({param_label})', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

        textstr = f'Mean: {np.mean(diff_elem):.4f}\nStd: {np.std(diff_elem):.4f}'
        ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    plot_file = output_dir / f"plots/dft_dftb_{param_label}_charge_comparison_by_element.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Saved per-element comparison plot to: {plot_file}")

    # Create summary plot showing all elements together
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # 1. All elements scatter plot with different colors
    ax = axes[0, 0]
    for elem in sorted(element_stats.keys()):
        stats_elem = element_stats[elem]
        color = element_colors.get(elem, 'gray')
        ax.scatter(stats_elem['dftb'], stats_elem['dft'], alpha=0.3, s=2,
                  color=color, label=f'{elem} (N={stats_elem["count"]})', edgecolors='none')

    # Set axis limits with padding
    # Use same scale for both axes so diagonal line is at 45 degrees
    dftb_min, dftb_max = dftb_flat.min(), dftb_flat.max()
    dft_min, dft_max = dft_flat.min(), dft_flat.max()

    # Find overall min and max across both dimensions
    overall_min = min(dftb_min, dft_min)
    overall_max = max(dftb_max, dft_max)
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
    ax.set_xlabel('DFTB Charge (e)', fontsize=12)
    ax.set_ylabel('DFT Charge (e)', fontsize=12)
    ax.set_title('DFT vs DFTB Charges - All Elements', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3)

    # 2. Error distribution by element
    ax = axes[0, 1]
    for elem in sorted(element_stats.keys()):
        stats_elem = element_stats[elem]
        color = element_colors.get(elem, 'gray')
        ax.hist(stats_elem['diff'], bins=50, alpha=0.5, label=elem, color=color, edgecolor='black', linewidth=0.5)

    ax.axvline(0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Difference (DFT - DFTB) (e)', fontsize=12)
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
    for bar, mae in zip(bars, maes):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mae:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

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

    summary_plot_file = output_dir / f"plots/dft_dftb_{param_label}_charge_comparison_summary.png"
    plt.savefig(summary_plot_file, dpi=300, bbox_inches='tight')
    print(f"Saved summary comparison plot to: {summary_plot_file}")

    # Save numerical comparison data
    comparison_file = output_dir / "npzs/dft_dftb_comparison_data.npz"
    np.savez_compressed(comparison_file,
                       mol_ids=np.array(mol_ids_matched),
                       dft_charges=np.array(dft_charges_list, dtype=object),
                       dftb_charges=np.array(dftb_charges_list, dtype=object),
                       elements=np.array(elements_list, dtype=object),
                       per_molecule_mae=mol_errors,
                       element_stats=element_stats)

    print(f"Saved comparison data to: {comparison_file}")

    # Save text summary
    summary_file = output_dir / "comparison_txts/dft_dftb_comparison_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("DFT vs DFTB Mulliken Charge Comparison\n")
        f.write("="*60 + "\n\n")
        f.write(f"Number of molecules compared: {len(mol_ids_matched)}\n")
        f.write(f"Total number of atoms: {len(dft_flat)}\n\n")

        f.write("OVERALL STATISTICS\n")
        f.write("-"*60 + "\n\n")
        f.write("Per-atom statistics:\n")
        f.write(f"  MAE:  {mae:.6f} e\n")
        f.write(f"  RMSE: {rmse:.6f} e\n")
        f.write(f"  Max error: {max_error:.6f} e\n")
        f.write(f"  Correlation: {correlation:.6f}\n")
        f.write(f"  Mean error: {np.mean(diff):.6f} e\n")
        f.write(f"  Std error: {np.std(diff):.6f} e\n\n")
        f.write(f"DFT charges  - Mean: {np.mean(dft_flat):.6f}, Std: {np.std(dft_flat):.6f}\n")
        f.write(f"DFTB charges - Mean: {np.mean(dftb_flat):.6f}, Std: {np.std(dftb_flat):.6f}\n\n")
        f.write("Per-molecule MAE statistics:\n")
        f.write(f"  Mean: {np.mean(mol_errors):.6f} e\n")
        f.write(f"  Median: {np.median(mol_errors):.6f} e\n")
        f.write(f"  Std: {np.std(mol_errors):.6f} e\n")
        f.write(f"  Min: {np.min(mol_errors):.6f} e\n")
        f.write(f"  Max: {np.max(mol_errors):.6f} e\n\n")
        f.write("Linear regression (DFT = slope * DFTB + intercept):\n")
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
            f.write(f"  DFT charges  - Mean: {stats_elem['dft_mean']:.6f}, Std: {stats_elem['dft_std']:.6f}\n")
            f.write(f"  DFTB charges - Mean: {stats_elem['dftb_mean']:.6f}, Std: {stats_elem['dftb_std']:.6f}\n")
            f.write(f"  Mean error: {np.mean(stats_elem['diff']):.6f} e\n")
            f.write(f"  Std error: {np.std(stats_elem['diff']):.6f} e\n")

            # Linear regression for each element
            slope_elem, intercept_elem, r_elem, _, _ = stats.linregress(stats_elem['dftb'], stats_elem['dft'])
            f.write(f"  Linear fit: slope={slope_elem:.6f}, intercept={intercept_elem:.6f}, R²={r_elem**2:.6f}\n")
            f.write("\n")

    print(f"Saved summary to: {summary_file}")
    print("\nComparison complete!")


if __name__ == "__main__":
    main()
