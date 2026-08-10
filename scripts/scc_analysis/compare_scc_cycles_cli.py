#!/usr/bin/env python3
"""
Compare SCC cycle counts between two sets of DFTB+ calculations.

Matches calculation directories by their relative path below each root, extracts
the number of SCC cycles and the convergence status from every ``detailed.out``,
and reports how often the ML-initialised runs converge in fewer cycles than the
reference runs. Writes a three-panel figure and a plain-text report.

Example:
    python compare_scc_cycles_cli.py \
        calcs/ml_charges/ calcs/reference/ \
        --output-dir scc_analysis_output/ \
        --tag qm9_e5
"""
import argparse
import os
import re
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCC_LINE_PATTERN = re.compile(
    r'\s+(\d+)\s+-?\d+\.\d+E[+-]\d+\s+-?\d+\.\d+E[+-]\d+\s+\d+\.\d+E[+-]\d+'
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare SCC cycles between ML-initialised and reference DFTB+ calculations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("ml_dir", type=Path,
                        help="Root directory of the ML-initialised calculations")
    parser.add_argument("reference_dir", type=Path,
                        help="Root directory of the reference calculations")
    parser.add_argument("--output-dir", type=Path, default=Path("."),
                        help="Directory for the figure and the text report")
    parser.add_argument("--tag", default=None,
                        help="Suffix appended to the default output file names")
    parser.add_argument("--output-histogram", type=Path, default=None,
                        help="Explicit path for the figure, overrides --output-dir/--tag")
    parser.add_argument("--output-data", type=Path, default=None,
                        help="Explicit path for the text report, overrides --output-dir/--tag")
    parser.add_argument("--strip-prefix", nargs="*", default=["calc_"], metavar="PREFIX",
                        help="Prefixes removed from the top-level directory name before matching "
                             "the two directory trees against each other")
    parser.add_argument("--num-processes", type=int, default=os.cpu_count(),
                        help="Number of worker processes used to parse detailed.out files")
    parser.add_argument("--bins", type=int, default=40,
                        help="Number of histogram bins for the difference distributions")
    parser.add_argument("--dpi", type=int, default=300,
                        help="Resolution of the saved figure")

    args = parser.parse_args()

    suffix = f"_{args.tag}" if args.tag else ""
    if args.output_histogram is None:
        args.output_histogram = args.output_dir / f"scc_comparison_histogram{suffix}.png"
    if args.output_data is None:
        args.output_data = args.output_dir / f"scc_comparison_data{suffix}.txt"

    return args


def extract_scc_cycles_single(detailed_out_file):
    try:
        with open(detailed_out_file, 'r') as f:
            content = f.read()

        matches = SCC_LINE_PATTERN.findall(content)
        cycles = int(matches[-1]) if matches else None
        converged = 'SCC converged' in content

        return cycles, converged, str(detailed_out_file)

    except OSError:
        return None, False, str(detailed_out_file)


def normalize_dir_name(name, prefixes):
    for prefix in prefixes:
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def relative_key(detailed_out_file, root, prefixes):
    parts = list(detailed_out_file.parent.relative_to(root).parts)
    if not parts:
        return "."
    parts[0] = normalize_dir_name(parts[0], prefixes)
    return str(Path(*parts))


def match_calculations(ml_dir, reference_dir, prefixes):
    ml_files = list(ml_dir.glob("**/detailed.out"))
    reference_files = list(reference_dir.glob("**/detailed.out"))

    print(f"Found {len(ml_files)} ML detailed.out files")
    print(f"Found {len(reference_files)} reference detailed.out files")

    reference_map = {relative_key(f, reference_dir, prefixes): f for f in reference_files}

    matched = []
    for ml_file in ml_files:
        key = relative_key(ml_file, ml_dir, prefixes)
        if key in reference_map:
            matched.append((key, ml_file, reference_map[key]))

    return matched


def make_figure(differences, counts, args):
    ml_better, equal, reference_better = counts

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    categories = ['ML Better\n(fewer cycles)', 'Equal\nSCC Cycles', 'Reference Better\n(fewer cycles)']
    colors = ['#2ecc71', '#95a5a6', '#e74c3c']
    bars = axes[0].bar(categories, counts, color=colors, edgecolor='black', linewidth=1.5)

    axes[0].set_ylabel('Number of Calculations', fontsize=12)
    axes[0].set_title(f'ML vs Reference SCC Cycles Comparison (n={len(differences)})',
                      fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')

    for bar, count in zip(bars, counts):
        percentage = 100 * count / len(differences)
        axes[0].text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                     f'{count}\n({percentage:.1f}%)',
                     ha='center', va='bottom', fontsize=11, fontweight='bold')

    axes[0].set_ylim(0, max(counts) * 1.10)

    for ax, title, ylabel in (
        (axes[1], 'Difference Distribution (Linear Scale)', 'Frequency'),
        (axes[2], 'Difference Distribution (Log Scale)', 'Frequency (log scale)'),
    ):
        ax.hist(differences, bins=args.bins, alpha=0.7, color='#3498db', edgecolor='black')
        ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero difference')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Difference in SCC Cycles (negative = ML better)', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.locator_params(axis='x', nbins=15)
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[2].set_yscale('log')

    stats_text = (f'Mean: {np.mean(differences):.1f}\n'
                  f'Median: {np.median(differences):.1f}\n'
                  f'Std: {np.std(differences):.1f}')
    axes[1].text(0.05, 0.95, stats_text, transform=axes[1].transAxes,
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(args.output_histogram, dpi=args.dpi, bbox_inches='tight')
    plt.close(fig)


def format_table(names, ml_cycles_list, reference_cycles_list, differences):
    col1_width = max(max(len(name) for name in names), len("Name"))
    col_width = 15
    sep = "     "
    table_width = col1_width + 3 * (len(sep) + col_width)

    lines = ["Per-calculation comparison:", "=" * table_width]
    lines.append(f"{'Name':<{col1_width}}{sep}{'ML_Cycles':<{col_width}}"
                 f"{sep}{'Reference_Cycles':<{col_width}}{sep}{'Difference':<{col_width}}")
    lines.append("-" * table_width)
    for name, ml, reference, diff in zip(names, ml_cycles_list, reference_cycles_list, differences):
        lines.append(f"{name:<{col1_width}}{sep}{str(ml):<{col_width}}"
                     f"{sep}{str(reference):<{col_width}}{sep}{str(diff):<{col_width}}")
    lines.append("=" * table_width)

    return "\n".join(lines) + "\n"


def format_statistics(label, values):
    return (f"{label}:\n"
            f"Mean: {np.mean(values):.2f}\n"
            f"Median: {np.median(values):.2f}\n"
            f"Min: {np.min(values)}\n"
            f"Max: {np.max(values)}\n"
            f"Std: {np.std(values):.2f}")


def main():
    args = parse_args()
    args.output_histogram.parent.mkdir(parents=True, exist_ok=True)
    args.output_data.parent.mkdir(parents=True, exist_ok=True)

    print("Comparing SCC cycles between ML and reference calculations...")

    matched = match_calculations(args.ml_dir, args.reference_dir, args.strip_prefix)
    if not matched:
        print("No matching calculations found!")
        return

    print(f"Found {len(matched)} matching calculations")
    print(f"Processing in parallel using {args.num_processes} cores...")

    names = [entry[0] for entry in matched]
    with Pool(processes=args.num_processes) as pool:
        ml_results = pool.map(extract_scc_cycles_single, [entry[1] for entry in matched])
        reference_results = pool.map(extract_scc_cycles_single, [entry[2] for entry in matched])

    ml_cycles_list = []
    reference_cycles_list = []
    differences = []
    successful_names = []
    both_converged = 0
    ml_only_converged = 0
    reference_only_converged = 0
    neither_converged = 0
    failed_pairs = 0

    for name, (ml_cycles, ml_converged, _), (ref_cycles, ref_converged, _) in zip(
            names, ml_results, reference_results):

        if ml_converged and ref_converged:
            both_converged += 1
        elif ml_converged:
            ml_only_converged += 1
        elif ref_converged:
            reference_only_converged += 1
        else:
            neither_converged += 1

        if ml_cycles is not None and ref_cycles is not None:
            ml_cycles_list.append(ml_cycles)
            reference_cycles_list.append(ref_cycles)
            differences.append(ml_cycles - ref_cycles)
            successful_names.append(name)
        else:
            failed_pairs += 1

    convergence_summary = (f"Convergence comparison:\n"
                           f"Both converged: {both_converged}\n"
                           f"ML only converged: {ml_only_converged}\n"
                           f"Reference only converged: {reference_only_converged}\n"
                           f"Neither converged: {neither_converged}")

    print(f"""
Results:
Successfully compared: {len(ml_cycles_list)} pairs
Failed pairs: {failed_pairs}

{convergence_summary}""")

    if not ml_cycles_list:
        print("No SCC cycle counts could be extracted!")
        return

    ml_better = sum(1 for d in differences if d < 0)
    equal = sum(1 for d in differences if d == 0)
    reference_better = sum(1 for d in differences if d > 0)
    relative_mean = np.mean(differences) / np.mean(reference_cycles_list) * 100

    statistics_summary = (f"{format_statistics('ML SCC Cycles Statistics', ml_cycles_list)}\n\n"
                          f"{format_statistics('Reference SCC Cycles Statistics', reference_cycles_list)}\n\n"
                          f"Difference (ML - Reference) Statistics:\n"
                          f"Mean: {np.mean(differences):.2f} ({relative_mean:.2f}%)\n"
                          f"Median: {np.median(differences):.2f}\n"
                          f"Min: {np.min(differences)}\n"
                          f"Max: {np.max(differences)}\n"
                          f"Std: {np.std(differences):.2f}")

    performance_summary = (
        f"Performance Comparison:\n"
        f"ML used fewer cycles: {ml_better}/{len(differences)} cases "
        f"({100 * ml_better / len(differences):.1f}%)\n"
        f"Equal SCC cycles: {equal}/{len(differences)} cases "
        f"({100 * equal / len(differences):.1f}%)\n"
        f"Reference used fewer cycles: {reference_better}/{len(differences)} cases "
        f"({100 * reference_better / len(differences):.1f}%)")

    print(f"\n{statistics_summary}\n\n{performance_summary}")

    make_figure(differences, (ml_better, equal, reference_better), args)
    print(f"\nHistogram saved to: {args.output_histogram}")

    report = f"""SCC Cycles Comparison: ML vs Reference
======================================

ML Directory: {args.ml_dir}
Reference Directory: {args.reference_dir}

Total matched pairs: {len(ml_cycles_list)}
Failed pairs: {failed_pairs}

{convergence_summary}

{statistics_summary}

{performance_summary}

"""
    report += format_table(successful_names, ml_cycles_list, reference_cycles_list, differences)

    with open(args.output_data, 'w') as f:
        f.write(report)

    print(f"Data saved to: {args.output_data}")


if __name__ == "__main__":
    main()
