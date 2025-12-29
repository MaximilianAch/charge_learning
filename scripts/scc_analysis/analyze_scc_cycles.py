#!/usr/bin/env python3
import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from multiprocessing import Pool
num_processes = 36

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
    calc_dir = "/home/achmaxim/Research/charge_learning/data/qm9/calcs_PTBP"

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

    for cycles, converged, filepath in results:
        if cycles is not None:
            scc_cycles.append(cycles)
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
        output_file = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/scc_cycles_histogram.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"\nHistogram saved to: {output_file}")

        # Save data to text file
        data_file = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/scc_cycles_data.txt"
        with open(data_file, 'w') as f:
            f.write("SCC Cycles Analysis\n")
            f.write("==================\n\n")
            f.write(f"Total calculations: {len(scc_cycles)}\n")
            f.write(f"Converged: {len(converged_cycles)}\n")
            f.write(f"Non-converged: {len(non_converged_cycles)}\n")
            f.write(f"Failed to parse: {failed_to_parse}\n\n")
            f.write(f"Statistics (all calculations):\n")
            f.write(f"Mean: {np.mean(scc_cycles):.2f}\n")
            f.write(f"Median: {np.median(scc_cycles):.2f}\n")
            f.write(f"Min: {np.min(scc_cycles)}\n")
            f.write(f"Max: {np.max(scc_cycles)}\n")
            f.write(f"Std: {np.std(scc_cycles):.2f}\n\n")

            if converged_cycles:
                f.write(f"Statistics (converged only):\n")
                f.write(f"Mean: {np.mean(converged_cycles):.2f}\n")
                f.write(f"Median: {np.median(converged_cycles):.2f}\n")
                f.write(f"Min: {np.min(converged_cycles)}\n")
                f.write(f"Max: {np.max(converged_cycles)}\n")
                f.write(f"Std: {np.std(converged_cycles):.2f}\n\n")

            f.write("Raw data (cycles for each calculation):\n")
            for cycle in sorted(scc_cycles):
                f.write(f"{cycle}\n")

        print(f"Data saved to: {data_file}")

        plt.show()

    else:
        print("No SCC cycle data found!")

if __name__ == "__main__":
    main()