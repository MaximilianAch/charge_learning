#!/usr/bin/env python3
"""
Run batched DFTB+ calculations with ML-predicted initial charges.

This script runs DFTB+ calculations in parallel on molecules with ML-predicted
initial charges that were prepared by prepare_dftb_ml_charges.py.
"""
import os
import time
import pickle
import subprocess
from pathlib import Path
from multiprocessing import Pool


param_label = "mio" # DFTB calculation parameterization
param_label_ml = "DFT" # ML charges

# params = [['mio', '3ob'], ['3ob', 'mio'], ['mio', 'PTBP'], ['PTBP', 'mio'], ['3ob', 'PTBP'], ['PTBP', '3ob'], ['3ob', '3ob'], ['PTBP', 'PTBP'], ['mio', 'mio']]
# for param_label, param_label_ml in params:

if param_label != param_label_ml:
    print(f"DFTB parameterization: {param_label} with ML charges from {param_label_ml}")
else:
    print(f"DFTB parameterization and ML charges: {param_label}")


def run_single_dftb_calculation(calc_info):
    """Run DFTB+ calculation for a single molecule - for multiprocessing"""
    calc_dir, mol_id = calc_info

    try:
        # Run DFTB+ calculation
        result = subprocess.run(["dftb+"], cwd=calc_dir,
                            capture_output=True, text=True, timeout=None)

        if result.returncode == 0:
            return f"SUCCESS: mol_{mol_id}"
        else:
            # Save error log
            with open(os.path.join(calc_dir, "error.log"), 'w') as f:
                f.write(result.stderr)
            return f"FAILED: mol_{mol_id}"

    except subprocess.TimeoutExpired:
        return f"TIMEOUT: mol_{mol_id}"
    except Exception as e:
        return f"ERROR: mol_{mol_id} - {str(e)}"


def run_parallel_dftb_calculations(dftb_dir, molecular_results, num_processes=71):
    """
    Run DFTB+ calculations in parallel using multiprocessing.

    Args:
        dftb_dir: Directory containing DFTB+ input files
        molecular_results: List of molecular prediction results
        num_processes: Number of parallel processes to use
    """
    # Prepare calculation information
    calc_infos = []
    for mol_result in molecular_results:
        mol_id = mol_result['mol_id']
        calc_dir = dftb_dir / f"calc_{mol_id}"
        calc_infos.append((str(calc_dir), mol_id))

    total_calcs = len(calc_infos)
    print(f"Running {total_calcs} DFTB+ calculations using {num_processes} processes...")

    start_time = time.time()

    # Run calculations in parallel
    with Pool(processes=num_processes) as pool:
        results = pool.map(run_single_dftb_calculation, calc_infos)

    # Count and categorize results
    successful_results = [r for r in results if r.startswith("SUCCESS")]
    failed_results = [r for r in results if r.startswith("FAILED")]
    timeout_results = [r for r in results if r.startswith("TIMEOUT")]
    error_results = [r for r in results if r.startswith("ERROR")]

    successful = len(successful_results)
    failed = len(failed_results)
    timeouts = len(timeout_results)
    errors = len(error_results)

    # Print final results
    elapsed = time.time() - start_time
    print(f"\nDFTB+ calculations completed in {elapsed/60:.1f} minutes")
    print(f"Results: {successful} successful, {failed} failed, {timeouts} timeouts, {errors} errors")
    print(f"Average rate: {total_calcs/elapsed:.1f} calculations per second")

    # Save results summary
    results_file = dftb_dir / 'calculation_results.txt'
    with open(results_file, 'w') as f:
        f.write("DFTB+ Calculation Results Summary\n")
        f.write("=================================\n\n")
        f.write(f"Total calculations: {total_calcs}\n")
        f.write(f"Successful: {successful}\n")
        f.write(f"Failed: {failed}\n")
        f.write(f"Timeouts: {timeouts}\n")
        f.write(f"Errors: {errors}\n")
        f.write(f"Runtime: {elapsed/60:.1f} minutes\n")
        f.write(f"Average rate: {total_calcs/elapsed:.1f} calc/s\n\n")

        if failed_results:
            f.write(f"Failed calculations ({len(failed_results)}):\n")
            for result in failed_results:
                f.write(f"  {result}\n")

        if timeout_results:
            f.write(f"\nTimeout calculations ({len(timeout_results)}):\n")
            for result in timeout_results:
                f.write(f"  {result}\n")

        if error_results:
            f.write(f"\nError calculations ({len(error_results)}):\n")
            for result in error_results:
                f.write(f"  {result}\n")

    print(f"Results summary saved to: {results_file}")

    return {
        'successful': successful,
        'failed': failed,
        'timeouts': timeouts,
        'errors': errors,
        'total': total_calcs,
        'elapsed': elapsed
    }


def load_molecular_results(results_file):
    """
    Load molecular results from pickle file.

    Args:
        results_file: Path to molecular_predictions.pkl file

    Returns:
        list: List of molecular prediction results
    """
    with open(results_file, 'rb') as f:
        return pickle.load(f)


def main():
    """Main function to run batched DFTB+ calculations."""
    import argparse

    parser = argparse.ArgumentParser(description='Run batched DFTB+ calculations with ML initial charges')
    if param_label_ml == param_label:
        parser.add_argument('--dftb-dir',
                        default=f'/work/home/achmaxim/Research/charge_learning/qm9/ml/calcs/calcs_{param_label}',
                        help='Directory containing DFTB+ input files')
    else:
        parser.add_argument('--dftb-dir',
                    default=f'/work/home/achmaxim/Research/charge_learning/qm9/ml/calcs/calcs_{param_label}_{param_label_ml}chg',
                    help='Directory containing DFTB+ input files')
    parser.add_argument('--num-processes', '-p', type=int, default=71,
                    help='Number of processes for parallelization')
    parser.add_argument('--molecular-results',
                    help='Path to prediction pkl file (auto-detected if not provided)')

    args = parser.parse_args()

    dftb_dir = Path(args.dftb_dir)

    # Check if DFTB directory exists
    if not dftb_dir.exists():
        print(f"Error: DFTB directory not found: {dftb_dir}")
        return

    # Auto-detect molecular results file if not provided
    if args.molecular_results:
        results_file = Path(args.molecular_results)
    else:
        results_file = dftb_dir / f'predictions_{param_label_ml}.pkl'

    if not results_file.exists():
        print(f"Error: Molecular results file not found: {results_file}")
        print("Make sure to run prepare_dftb_ml_charges.py first to generate the predictions.")
        return

    print("Loading molecular results...")
    molecular_results = load_molecular_results(results_file)
    print(f"Loaded {len(molecular_results)} molecular predictions")

    print(f"Starting parallel DFTB+ calculations with {args.num_processes} processes...")
    calc_results = run_parallel_dftb_calculations(dftb_dir, molecular_results, args.num_processes)

    print(f"\n=== DFTB+ Results Summary ===")
    print(f"Total calculations: {calc_results['total']}")
    print(f"Successful: {calc_results['successful']}")
    print(f"Failed: {calc_results['failed']}")
    print(f"Timeouts: {calc_results['timeouts']}")
    print(f"Errors: {calc_results['errors']}")
    print(f"Success rate: {calc_results['successful']/calc_results['total']*100:.1f}%")
    print(f"Runtime: {calc_results['elapsed']/60:.1f} minutes")


if __name__ == "__main__":
    main()