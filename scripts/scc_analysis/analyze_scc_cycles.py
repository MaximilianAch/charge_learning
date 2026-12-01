#!/usr/bin/env python3
"""
Usage:
    uv run python scripts/scc_analysis/analyze_scc_cycles.py <calc_dir> [--output-prefix PREFIX]
"""
import argparse
import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from multiprocessing import Pool

num_processes = 71

def extract_scc_cycles_single(detailed_out_file):
    """Extract the number of SCC cycles and convergence status from a single detailed.out file"""
    try:
        with open(detailed_out_file, 'r') as f:
            content = f.read()

        # Look for the SCC iteration table
        # Pattern: lines with "iSCC Total electronic" followed by iteration number
        pattern = r'\s+(\d+)\s+-?\d+\.\d+E[+-]\d+\s+-?\d+\.\d+E[+-]\d+\s+\d+\.\d+E[+-]\d+'
        matches = re.findall(pattern, content)

        cycles = None
        if matches:
            # Return the highest iteration number (last SCC cycle)
            cycles = int(matches[-1])

        # Check convergence
        converged = 'SCC converged' in content

        return cycles, converged, str(detailed_out_file)

    except Exception as e:
        return None, False, str(detailed_out_file)

def main():
    parser = argparse.ArgumentParser(description='Histogram of SCC cycles over all */detailed.out files in a directory')
    parser.add_argument('calc_dir')
    parser.add_argument('--output-prefix', default='scc_cycles')
    args = parser.parse_args()
    calc_dir = args.calc_dir
    output_histogram = f"{args.output_prefix}_histogram.png"
    output_data = f"{args.output_prefix}_data.txt"

    print("Analyzing SCC cycles from all calculations...")

    # Find all detailed.out files
    detailed_files = list(Path(calc_dir).glob("*/detailed.out"))
    total_files = len(detailed_files)

    print(f"Found {total_files} detailed.out files")
    print(f"Processing in parallel using {num_processes} cores...")

    # Process files in parallel
    with Pool(processes=num_processes) as pool:
        results = pool.map(extract_scc_cycles_single, detailed_files)

    # Collect results
    scc_cycles = []
    converged_cycles = []
    non_converged_cycles = []
    failed_to_parse = 0
    per_calc_data = []

    for cycles, converged, filepath in results:
        if cycles is not None:
            scc_cycles.append(cycles)
            calc_name = Path(filepath).parent.name
            per_calc_data.append((calc_name, cycles, converged))
            if converged:
                converged_cycles.append(cycles)
            else:
                non_converged_cycles.append(cycles)
        else:
            failed_to_parse += 1

    print(f"\nResults:")
    print(f"Total calculations analyzed: {len(scc_cycles)}")
    print(f"Converged calculations: {len(converged_cycles)}")
    print(f"Non-converged calculations: {len(non_converged_cycles)}")
    print(f"Failed to parse: {failed_to_parse}")

    if scc_cycles:
        print(f"\nSCC Cycle Statistics:")
        print(f"Mean: {np.mean(scc_cycles):.2f}")
        print(f"Median: {np.median(scc_cycles):.2f}")
        print(f"Min: {np.min(scc_cycles)}")
        print(f"Max: {np.max(scc_cycles)}")
        print(f"Std: {np.std(scc_cycles):.2f}")

        # Create histogram
        plt.figure(figsize=(12, 8))

        # Plot all calculations
        plt.subplot(2, 1, 1)
        plt.hist(scc_cycles, bins=50, alpha=0.7, color='blue', edgecolor='black')
        plt.title(f'SCC Cycles Distribution - All Calculations (n={len(scc_cycles)})')
        plt.xlabel('Number of SCC Cycles')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)

        # Add statistics text
        stats_text = f'Mean: {np.mean(scc_cycles):.1f}\nMedian: {np.median(scc_cycles):.1f}\nStd: {np.std(scc_cycles):.1f}'
        plt.text(0.7, 0.7, stats_text, transform=plt.gca().transAxes,
                bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.5))

        # Plot converged vs non-converged
        plt.subplot(2, 1, 2)
        plt.hist([converged_cycles, non_converged_cycles],
                bins=50, alpha=0.7,
                label=[f'Converged (n={len(converged_cycles)})', f'Non-converged (n={len(non_converged_cycles)})'],
                color=['green', 'red'], edgecolor='black')
        plt.title('SCC Cycles Distribution - Converged vs Non-converged')
        plt.xlabel('Number of SCC Cycles')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save the plot
        plt.savefig(output_histogram, dpi=300, bbox_inches='tight')
        print(f"\nHistogram saved to: {output_histogram}")

        # Save data to text file
        with open(output_data, 'w') as f:
            output = f"""SCC Cycles Analysis
==================

Total calculations: {len(scc_cycles)}
Converged: {len(converged_cycles)}
Non-converged: {len(non_converged_cycles)}
Failed to parse: {failed_to_parse}

Statistics (all calculations):
Mean: {np.mean(scc_cycles):.2f}
Median: {np.median(scc_cycles):.2f}
Min: {np.min(scc_cycles)}
Max: {np.max(scc_cycles)}
Std: {np.std(scc_cycles):.2f}
"""

            if converged_cycles:
                output += f"""
Statistics (converged only):
Mean: {np.mean(converged_cycles):.2f}
Median: {np.median(converged_cycles):.2f}
Min: {np.min(converged_cycles)}
Max: {np.max(converged_cycles)}
Std: {np.std(converged_cycles):.2f}
"""

            sorted_data = sorted(per_calc_data, key=lambda x: x[0])
            max_name_len = max(max(len(calc_name) for calc_name, _, _ in sorted_data), len("Calculation"))
            col1_width = max_name_len
            col2_width = 15
            col3_width = 12
            sep1 = "     "
            sep2 = "  "
            table_width = col1_width + len(sep1) + col2_width + len(sep2) + col3_width

            output += f"\nPer-calculation comparison:\n"
            output += "=" * table_width + "\n"
            output += f"{'Calculation':<{col1_width}}{sep1}{'SCC Cycles':<{col2_width}}{sep2}{'Converged':<{col3_width}}\n"
            output += "-" * table_width + "\n"
            for calc_name, cycles, converged in sorted_data:
                converged_str = "Yes" if converged else "No"
                output += f"{calc_name:<{col1_width}}{sep1}{str(cycles):<{col2_width}}{sep2}{converged_str:<{col3_width}}\n"
            output += "=" * table_width + "\n"

            output += "\nRaw data (cycles for each calculation):\n"
            output += '\n'.join(str(cycle) for cycle in sorted(scc_cycles))

            f.write(output)

        print(f"Data saved to: {output_data}")

        plt.show()

    else:
        print("No SCC cycle data found!")

if __name__ == "__main__":
    main()