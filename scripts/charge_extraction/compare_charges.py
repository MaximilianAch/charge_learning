#!/usr/bin/env python3
"""
Compare per-atom charges from two datasets, e.g. DFT vs DFTB or two DFTB parameterizations.
Only molecules present in both files with matching elements are compared. DFTB datasets written by
extract_dftb_charges.py store electron populations, so list their labels under --populations to convert
them to net charges (valence electrons - population).

Usage:
    uv run python scripts/charge_extraction/compare_charges.py <a.npz> <b.npz> --labels A B \
        [--populations A B] [--output-dir DIR]

Examples:
    uv run python scripts/charge_extraction/compare_charges.py npzs/qm9_charges_dataset_DFT.npz \
        npzs/qm9_charges_dataset_3ob_e5.npz --labels DFT 3ob --populations 3ob
    uv run python scripts/charge_extraction/compare_charges.py npzs/qm9_charges_dataset_3ob_e5.npz \
        npzs/qm9_charges_dataset_mio_e5.npz --labels 3ob mio --populations 3ob mio
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from charge_learning.ml.periodic_table import NUM_VALENCE_ELECTRONS

ELEMENT_COLORS = {'H': 'lightblue', 'C': 'gray', 'N': 'blue', 'O': 'red', 'F': 'green'}


def population_to_charge(populations, elements):
    return np.array([NUM_VALENCE_ELECTRONS[e] - p for p, e in zip(populations, elements)])


def load(path, is_population):
    d = np.load(path, allow_pickle=True)
    charges = d['all_charges']
    if is_population:
        charges = [population_to_charge(c, e) for c, e in zip(charges, d['all_elements'])]
    return {str(m).removeprefix('calc_'): (c, e) for m, c, e in zip(d['mol_ids'], charges, d['all_elements'])}


def padded_limits(*arrays):
    lo = min(a.min() for a in arrays)
    hi = max(a.max() for a in arrays)
    pad = (hi - lo) * 0.05 if hi > lo else 0.1
    return lo - pad, hi + pad


def main():
    ap = argparse.ArgumentParser(description='Compare per-atom charges from two datasets')
    ap.add_argument('file1')
    ap.add_argument('file2')
    ap.add_argument('--labels', nargs=2, required=True, metavar=('LABEL1', 'LABEL2'))
    ap.add_argument('--populations', nargs='*', default=[], metavar='LABEL',
                    help='labels whose file holds DFTB electron populations instead of net charges')
    ap.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    a = ap.parse_args()

    label1, label2 = a.labels
    if label1 == label2:
        sys.exit("Labels must differ")
    unknown = set(a.populations) - {label1, label2}
    if unknown:
        sys.exit(f"--populations labels {sorted(unknown)} are not in --labels")
    name = f"{label1}_vs_{label2}"
    for sub in ('plots', 'npzs', 'comparison_txts'):
        (a.output_dir / sub).mkdir(parents=True, exist_ok=True)

    print(f"Loading {label1} from {a.file1}")
    data1 = load(a.file1, label1 in a.populations)
    print(f"Loading {label2} from {a.file2}")
    data2 = load(a.file2, label2 in a.populations)
    print(f"Loaded {len(data1)} molecules from {label1} and {len(data2)} from {label2}")

    common = sorted(set(data1) & set(data2))
    print(f"Found {len(common)} molecules in both datasets")
    if not common:
        sys.exit("No overlapping data found")

    charges1_list, charges2_list, elements_list, mol_ids_matched = [], [], [], []
    for mol_id in common:
        chg1, elem1 = data1[mol_id]
        chg2, elem2 = data2[mol_id]
        if len(chg1) != len(chg2):
            print(f"Warning: Molecule {mol_id} has {len(chg1)} atoms in {label1} and {len(chg2)} in {label2}")
            continue
        if not np.array_equal(elem1, elem2):
            print(f"Warning: Molecule {mol_id} has different elements in {label1} and {label2}")
            continue
        charges1_list.append(np.asarray(chg1, dtype=float))
        charges2_list.append(np.asarray(chg2, dtype=float))
        elements_list.append(elem1)
        mol_ids_matched.append(mol_id)
    print(f"Successfully matched {len(mol_ids_matched)} molecules")

    charges1_flat = np.concatenate(charges1_list)
    charges2_flat = np.concatenate(charges2_list)
    elements_flat = np.concatenate(elements_list)

    print("\n" + "=" * 60)
    print(f"CHARGE COMPARISON: {label1} vs {label2}")
    print("=" * 60)

    diff = charges1_flat - charges2_flat
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff ** 2))
    max_error = np.max(np.abs(diff))
    correlation = np.corrcoef(charges1_flat, charges2_flat)[0, 1]
    slope, intercept, r_value, _, _ = stats.linregress(charges2_flat, charges1_flat)

    print(f"\nPer-atom charge comparison:")
    print(f"  Number of atoms: {len(charges1_flat)}")
    print(f"  MAE:  {mae:.6f} e")
    print(f"  RMSE: {rmse:.6f} e")
    print(f"  Max error: {max_error:.6f} e")
    print(f"  Correlation: {correlation:.6f}")
    print(f"\n  {label1} charges - Mean: {np.mean(charges1_flat):.6f}, Std: {np.std(charges1_flat):.6f}")
    print(f"  {label2} charges - Mean: {np.mean(charges2_flat):.6f}, Std: {np.std(charges2_flat):.6f}")

    mol_errors = np.array([np.mean(np.abs(c1 - c2)) for c1, c2 in zip(charges1_list, charges2_list)])
    print(f"\nPer-molecule MAE statistics:")
    print(f"  Mean: {np.mean(mol_errors):.6f} e")
    print(f"  Median: {np.median(mol_errors):.6f} e")
    print(f"  Std: {np.std(mol_errors):.6f} e")
    print(f"  Min: {np.min(mol_errors):.6f} e")
    print(f"  Max: {np.max(mol_errors):.6f} e")

    print("\n" + "=" * 60)
    print("PER-ELEMENT CHARGE COMPARISON")
    print("=" * 60)

    element_stats = {}
    for elem in sorted(np.unique(elements_flat)):
        mask = elements_flat == elem
        chg1_elem = charges1_flat[mask]
        chg2_elem = charges2_flat[mask]
        diff_elem = chg1_elem - chg2_elem
        element_stats[elem] = {
            'count': len(chg1_elem),
            'charges1': chg1_elem,
            'charges2': chg2_elem,
            'diff': diff_elem,
            'mae': np.mean(np.abs(diff_elem)),
            'rmse': np.sqrt(np.mean(diff_elem ** 2)),
            'correlation': np.corrcoef(chg1_elem, chg2_elem)[0, 1],
            'mean1': np.mean(chg1_elem),
            'std1': np.std(chg1_elem),
            'mean2': np.mean(chg2_elem),
            'std2': np.std(chg2_elem),
        }
        s = element_stats[elem]
        print(f"\n{elem}:")
        print(f"  Count: {s['count']}")
        print(f"  MAE:  {s['mae']:.6f} e")
        print(f"  RMSE: {s['rmse']:.6f} e")
        print(f"  Correlation: {s['correlation']:.6f}")
        print(f"  {label1} - Mean: {s['mean1']:.6f}, Std: {s['std1']:.6f}")
        print(f"  {label2} - Mean: {s['mean2']:.6f}, Std: {s['std2']:.6f}")

    print("\nGenerating per-element comparison plots...")
    elements_sorted = sorted(element_stats)
    n_elements = len(elements_sorted)
    fig, axes = plt.subplots(n_elements, 2, figsize=(14, 4 * n_elements), squeeze=False)

    for idx, elem in enumerate(elements_sorted):
        s = element_stats[elem]
        color = ELEMENT_COLORS.get(elem, 'gray')

        ax = axes[idx, 0]
        ax.scatter(s['charges2'], s['charges1'], alpha=0.3, s=2, color=color, edgecolors='none')
        axis_min, axis_max = padded_limits(s['charges1'], s['charges2'])
        ax.plot([axis_min, axis_max], [axis_min, axis_max], 'r--', lw=1, label='y=x', alpha=0.5)
        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel(f'{label2} Charge (e)', fontsize=11)
        ax.set_ylabel(f'{label1} Charge (e)', fontsize=11)
        ax.set_title(f'{elem} - {label1} vs {label2} (N={s["count"]})', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.text(0.05, 0.95, f'MAE: {s["mae"]:.4f} e\nRMSE: {s["rmse"]:.4f} e\nR: {s["correlation"]:.4f}',
                transform=ax.transAxes, fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax = axes[idx, 1]
        ax.hist(s['diff'], bins=60, edgecolor='black', alpha=0.7, color=color)
        ax.axvline(np.mean(s['diff']), color='black', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(s["diff"]):.3f}')
        ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero error')
        ax.set_xlabel(f'Difference ({label1} - {label2}) (e)', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'{elem} - Deviation', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
        ax.text(0.95, 0.95, f'Mean: {np.mean(s["diff"]):.4f}\nStd: {np.std(s["diff"]):.4f}',
                transform=ax.transAxes, fontsize=9, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plot_file = a.output_dir / f"plots/{name}_comparison_by_element.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved per-element comparison plot to: {plot_file}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    colors_list = [ELEMENT_COLORS.get(e, 'gray') for e in elements_sorted]

    ax = axes[0, 0]
    for elem, color in zip(elements_sorted, colors_list):
        s = element_stats[elem]
        ax.scatter(s['charges2'], s['charges1'], alpha=0.3, s=2, color=color,
                   label=f'{elem} (N={s["count"]})', edgecolors='none')
    axis_min, axis_max = padded_limits(charges1_flat, charges2_flat)
    ax.plot([axis_min, axis_max], [axis_min, axis_max], 'k--', lw=2, label='y=x', alpha=0.5)
    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel(f'{label2} Charge (e)', fontsize=12)
    ax.set_ylabel(f'{label1} Charge (e)', fontsize=12)
    ax.set_title(f'{label1} vs {label2} Charges - All Elements', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    for elem, color in zip(elements_sorted, colors_list):
        ax.hist(element_stats[elem]['diff'], bins=50, alpha=0.5, label=elem, color=color,
                edgecolor='black', linewidth=0.5)
    ax.axvline(0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel(f'Difference ({label1} - {label2}) (e)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Deviation by Element', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    for ax, key, ylabel, title in [(axes[1, 0], 'mae', 'MAE (e)', 'Mean Absolute Error by Element'),
                                   (axes[1, 1], 'correlation', 'Correlation Coefficient', 'Correlation by Element')]:
        values = [element_stats[e][key] for e in elements_sorted]
        bars = ax.bar(elements_sorted, values, color=colors_list, edgecolor='black', linewidth=1.5)
        ax.set_xlabel('Element', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        if key == 'correlation':
            ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3, axis='y')
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(), f'{v:.3f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    summary_plot_file = a.output_dir / f"plots/{name}_comparison_summary.png"
    plt.savefig(summary_plot_file, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved summary comparison plot to: {summary_plot_file}")

    comparison_file = a.output_dir / f"npzs/{name}_comparison_data.npz"
    np.savez_compressed(comparison_file,
                        mol_ids=np.array(mol_ids_matched),
                        charges1=np.array(charges1_list, dtype=object),
                        charges2=np.array(charges2_list, dtype=object),
                        labels=np.array([label1, label2]),
                        elements=np.array(elements_list, dtype=object),
                        per_molecule_mae=mol_errors,
                        element_stats=element_stats)
    print(f"Saved comparison data to: {comparison_file}")

    summary_file = a.output_dir / f"comparison_txts/{name}_comparison_summary.txt"
    with open(summary_file, 'w') as f:
        f.write(f"{label1} vs {label2} Charge Comparison\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"{label1}: {a.file1}\n{label2}: {a.file2}\n\n")
        f.write(f"Number of molecules compared: {len(mol_ids_matched)}\n")
        f.write(f"Total number of atoms: {len(charges1_flat)}\n\n")
        f.write("OVERALL STATISTICS\n")
        f.write("-" * 60 + "\n\n")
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
        f.write(f"  R²: {r_value ** 2:.6f}\n\n")
        f.write("\nPER-ELEMENT STATISTICS\n")
        f.write("-" * 60 + "\n\n")
        for elem in elements_sorted:
            s = element_stats[elem]
            slope_elem, intercept_elem, r_elem, _, _ = stats.linregress(s['charges2'], s['charges1'])
            f.write(f"{elem}:\n")
            f.write(f"  Number of atoms: {s['count']}\n")
            f.write(f"  MAE:  {s['mae']:.6f} e\n")
            f.write(f"  RMSE: {s['rmse']:.6f} e\n")
            f.write(f"  Correlation: {s['correlation']:.6f}\n")
            f.write(f"  {label1} charges - Mean: {s['mean1']:.6f}, Std: {s['std1']:.6f}\n")
            f.write(f"  {label2} charges - Mean: {s['mean2']:.6f}, Std: {s['std2']:.6f}\n")
            f.write(f"  Mean error: {np.mean(s['diff']):.6f} e\n")
            f.write(f"  Std error: {np.std(s['diff']):.6f} e\n")
            f.write(f"  Linear fit: slope={slope_elem:.6f}, intercept={intercept_elem:.6f}, R²={r_elem ** 2:.6f}\n\n")
    print(f"Saved summary to: {summary_file}")
    print("\nComparison complete!")


if __name__ == "__main__":
    main()
