#!/usr/bin/env python3
"""
Compare SCC cycles between ML-initialized and regular DFTB+ calculations.

This script compares the number of SCC cycles needed for convergence between:
- ML-initialized calculations in /ml/calcs/
- Regular calculations in /calcs/

Only calculations present in both directories are compared.
"""
import os
import re
from pathlib import Path
import numpy as np
from multiprocessing import Pool, cpu_count


def extract_scc_cycles(detailed_out_path):
    """
    Extract the number of SCC cycles from a DFTB+ detailed.out file.

    Args:
        detailed_out_path: Path to the detailed.out file

    Returns:
        int: Number of SCC cycles, or None if not found
    """
    try:
        with open(detailed_out_path, 'r') as f:
            content = f.read()

        # Look for the SCC convergence table
        # Pattern: iSCC Total electronic   Diff electronic      SCC error
        #          XX   -0.23744100E+02   -0.21828939E-09    0.59194543E-05
        pattern = r'iSCC Total electronic.*?\n\s*(\d+)\s+'
        match = re.search(pattern, content)

        if match:
            return int(match.group(1))
        else:
            return None

    except Exception as e:
        print(f"Error reading {detailed_out_path}: {e}")
        return None



def get_common_calculations(ml_dir, regular_dir):
    """
    Find calculations present in both ML and regular directories.

    Args:
        ml_dir: Path to ML calculations directory
        regular_dir: Path to regular calculations directory

    Returns:
        list: List of common calculation directory names
    """
    ml_calcs = set()
    regular_calcs = set()

    # Get ML calculations
    for item in os.listdir(ml_dir):
        if item.startswith('calc_') and os.path.isdir(os.path.join(ml_dir, item)):
            ml_calcs.add(item)

    # Get regular calculations
    for item in os.listdir(regular_dir):
        if item.startswith('calc_') and os.path.isdir(os.path.join(regular_dir, item)):
            regular_calcs.add(item)

    # Find common calculations
    common = sorted(list(ml_calcs.intersection(regular_calcs)))

    print(f"ML calculations found: {len(ml_calcs)}")
    print(f"Regular calculations found: {len(regular_calcs)}")
    print(f"Common calculations: {len(common)}")

    return common


def process_single_calculation(args):
    """
    Process a single calculation for multiprocessing.

    Args:
        args: Tuple of (calc_name, ml_dir, regular_dir)

    Returns:
        dict: Result dictionary or None if failed
    """
    calc_name, ml_dir, regular_dir = args

    # Paths to detailed.out files
    ml_detailed = os.path.join(ml_dir, calc_name, 'detailed.out')
    regular_detailed = os.path.join(regular_dir, calc_name, 'detailed.out')

    # Extract SCC cycles
    ml_scc = extract_scc_cycles(ml_detailed)
    regular_scc = extract_scc_cycles(regular_detailed)

    if ml_scc is not None and regular_scc is not None:
        return {
            'calc_name': calc_name,
            'mol_id': calc_name.replace('calc_', ''),
            'ml_cycles': ml_scc,
            'regular_cycles': regular_scc,
            'difference': ml_scc - regular_scc
        }
    else:
        return None


def compare_scc_cycles(ml_dir, regular_dir, output_file=None, num_processes=None):
    """
    Compare SCC cycles between ML and regular calculations.

    Args:
        ml_dir: Path to ML calculations directory
        regular_dir: Path to regular calculations directory
        output_file: Optional path to save detailed results
        num_processes: Number of processes for parallelization (default: CPU count)

    Returns:
        dict: Statistics and results
    """
    common_calcs = get_common_calculations(ml_dir, regular_dir)

    if not common_calcs:
        print("No common calculations found!")
        return {}

    if num_processes is None:
        num_processes = cpu_count()

    print(f"Analyzing {len(common_calcs)} common calculations using {num_processes} processes...")

    # Prepare arguments for multiprocessing
    args_list = [(calc_name, ml_dir, regular_dir) for calc_name in common_calcs]

    # Process calculations in parallel
    with Pool(processes=num_processes) as pool:
        # Use imap for progress tracking
        results_raw = []
        processed = 0

        for result in pool.imap(process_single_calculation, args_list, chunksize=max(1, len(args_list) // (num_processes * 4))):
            if result is not None:
                results_raw.append(result)

            processed += 1
            if processed % 100 == 0:
                print(f"Processed {processed}/{len(common_calcs)} calculations...")

    print(f"Completed processing {len(common_calcs)} calculations")

    if not results_raw:
        print("No valid comparisons found!")
        return {}

    results = results_raw

    # Extract data for statistics
    ml_cycles = np.array([r['ml_cycles'] for r in results])
    regular_cycles = np.array([r['regular_cycles'] for r in results])
    differences = ml_cycles - regular_cycles

    stats = {
        'total_comparisons': len(results),
        'ml_mean': np.mean(ml_cycles),
        'ml_std': np.std(ml_cycles),
        'ml_median': np.median(ml_cycles),
        'ml_min': np.min(ml_cycles),
        'ml_max': np.max(ml_cycles),
        'regular_mean': np.mean(regular_cycles),
        'regular_std': np.std(regular_cycles),
        'regular_median': np.median(regular_cycles),
        'regular_min': np.min(regular_cycles),
        'regular_max': np.max(regular_cycles),
        'diff_mean': np.mean(differences),
        'diff_std': np.std(differences),
        'diff_median': np.median(differences),
        'diff_min': np.min(differences),
        'diff_max': np.max(differences),
        'ml_better': np.sum(differences < 0),
        'regular_better': np.sum(differences > 0),
        'same': np.sum(differences == 0),
        'ml_better_pct': np.sum(differences < 0) / len(differences) * 100,
        'regular_better_pct': np.sum(differences > 0) / len(differences) * 100,
        'same_pct': np.sum(differences == 0) / len(differences) * 100
    }

    # Print summary
    print(f"\n{'='*60}")
    print(f"SCC Cycles Comparison Summary")
    print(f"{'='*60}")
    print(f"Total comparisons: {stats['total_comparisons']}")
    print(f"\nML-initialized calculations:")
    print(f"  Mean cycles: {stats['ml_mean']:.2f} ± {stats['ml_std']:.2f}")
    print(f"  Median cycles: {stats['ml_median']:.0f}")
    print(f"  Range: {stats['ml_min']:.0f} - {stats['ml_max']:.0f}")
    print(f"\nRegular calculations:")
    print(f"  Mean cycles: {stats['regular_mean']:.2f} ± {stats['regular_std']:.2f}")
    print(f"  Median cycles: {stats['regular_median']:.0f}")
    print(f"  Range: {stats['regular_min']:.0f} - {stats['regular_max']:.0f}")
    print(f"\nDifference (ML - Regular):")
    print(f"  Mean difference: {stats['diff_mean']:.2f} ± {stats['diff_std']:.2f}")
    print(f"  Median difference: {stats['diff_median']:.0f}")
    print(f"  Range: {stats['diff_min']:.0f} - {stats['diff_max']:.0f}")
    print(f"\nPerformance comparison:")
    print(f"  ML better (fewer cycles): {stats['ml_better']} ({stats['ml_better_pct']:.1f}%)")
    print(f"  Regular better: {stats['regular_better']} ({stats['regular_better_pct']:.1f}%)")
    print(f"  Same cycles: {stats['same']} ({stats['same_pct']:.1f}%)")

    # Save detailed results if requested
    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            f.write("SCC Cycles Comparison Results\n")
            f.write("="*60 + "\n\n")

            # Write summary statistics
            f.write(f"Total comparisons: {stats['total_comparisons']}\n\n")
            f.write("ML-initialized calculations:\n")
            f.write(f"  Mean cycles: {stats['ml_mean']:.2f} ± {stats['ml_std']:.2f}\n")
            f.write(f"  Median cycles: {stats['ml_median']:.0f}\n")
            f.write(f"  Range: {stats['ml_min']:.0f} - {stats['ml_max']:.0f}\n\n")
            f.write("Regular calculations:\n")
            f.write(f"  Mean cycles: {stats['regular_mean']:.2f} ± {stats['regular_std']:.2f}\n")
            f.write(f"  Median cycles: {stats['regular_median']:.0f}\n")
            f.write(f"  Range: {stats['regular_min']:.0f} - {stats['regular_max']:.0f}\n\n")
            f.write("Difference (ML - Regular):\n")
            f.write(f"  Mean difference: {stats['diff_mean']:.2f} ± {stats['diff_std']:.2f}\n")
            f.write(f"  Median difference: {stats['diff_median']:.0f}\n")
            f.write(f"  Range: {stats['diff_min']:.0f} - {stats['diff_max']:.0f}\n\n")
            f.write("Performance comparison:\n")
            f.write(f"  ML better (fewer cycles): {stats['ml_better']} ({stats['ml_better_pct']:.1f}%)\n")
            f.write(f"  Regular better: {stats['regular_better']} ({stats['regular_better_pct']:.1f}%)\n")
            f.write(f"  Same cycles: {stats['same']} ({stats['same_pct']:.1f}%)\n\n")

            # Write detailed results
            f.write("Detailed Results:\n")
            f.write("-" * 60 + "\n")
            f.write(f"{'Calc_Name':<15} {'Mol_ID':<10} {'ML_Cycles':<10} {'Regular':<8} {'Diff':<6}\n")
            f.write("-" * 60 + "\n")

            # Sort by difference (most improvement first)
            results_sorted = sorted(results, key=lambda x: x['difference'])

            for result in results_sorted:
                f.write(f"{result['calc_name']:<15} {result['mol_id']:<10} "
                       f"{result['ml_cycles']:<10} {result['regular_cycles']:<8} "
                       f"{result['difference']:>6}\n")

        print(f"\nDetailed results saved to: {output_path}")

    return {
        'stats': stats,
        'results': results
    }


def main():
    """Main function to run the SCC cycles comparison."""
    import argparse

    parser = argparse.ArgumentParser(description='Compare SCC cycles between ML and regular DFTB+ calculations')
    parser.add_argument('--ml-dir',
                       default='/work/home/achmaxim/Research/charge_learning/qm9/ml/calcs',
                       help='Directory containing ML-initialized calculations')
    parser.add_argument('--regular-dir',
                       default='/work/home/achmaxim/Research/charge_learning/qm9/calcs',
                       help='Directory containing regular calculations')
    parser.add_argument('--output', '-o',
                       default='/work/home/achmaxim/Research/charge_learning/qm9/ml/scc_cycles_comparison.txt',
                       help='Output file for detailed results')
    parser.add_argument('--num-processes', '-p', type=int, default=32,
                       help='Number of processes for parallelization (default: CPU count)')

    args = parser.parse_args()

    # Check directories exist
    if not os.path.exists(args.ml_dir):
        print(f"Error: ML directory not found: {args.ml_dir}")
        return

    if not os.path.exists(args.regular_dir):
        print(f"Error: Regular directory not found: {args.regular_dir}")
        return

    print("Comparing SCC cycles between ML-initialized and regular DFTB+ calculations...")
    print(f"ML directory: {args.ml_dir}")
    print(f"Regular directory: {args.regular_dir}")
    print()

    # Run comparison
    results = compare_scc_cycles(args.ml_dir, args.regular_dir, args.output, args.num_processes)

    if results:
        print(f"\nComparison completed successfully!")


if __name__ == "__main__":
    main()