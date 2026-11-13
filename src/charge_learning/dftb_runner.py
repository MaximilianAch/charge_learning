import os
import subprocess
import time
from multiprocessing import Pool

_DFTB_EXE = 'dftb+'
_DFTB_ENV = {**os.environ, 'OMP_NUM_THREADS': '1'}

def run_single_calculation(calc_dir: str) -> str:
    calc_id = calc_dir

    try:
        os.makedirs(calc_dir, exist_ok=True)

        t0 = time.time()
        result = subprocess.run([_DFTB_EXE], cwd=calc_dir, env=_DFTB_ENV,
                              capture_output=True, text=True, timeout=None)
        elapsed = time.time() - t0

        if result.returncode == 0:
            return f"SUCCESS: {calc_id} ({elapsed:.2f}s)"
        else:
            with open(os.path.join(calc_dir, "error.log"), 'w') as f:
                f.write(result.stderr)
            return f"FAILED: {calc_id} ({elapsed:.2f}s)"

    except subprocess.TimeoutExpired:
        return f"TIMEOUT: {calc_id}"
    except Exception as e:
        return f"ERROR: {calc_id} - {str(e)}"

def find_calculation_directories(root_dir: str) -> list[str]:
    calc_dirs = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        has_gen = any(f.endswith('.gen') for f in filenames)
        if 'dftb_in.hsd' in filenames and has_gen:
            calc_dirs.append(dirpath)

    return sorted(calc_dirs)

def run_parallel_calculations(calc_dirs: list[str], num_processes: int,
                              dftb_exe: str = 'dftb+') -> dict:
    global _DFTB_EXE
    _DFTB_EXE = dftb_exe

    total_calcs = len(calc_dirs)
    print(f"Found {total_calcs} calculations that need to be run using {num_processes} cores")

    start_time = time.time()

    with Pool(processes=num_processes) as pool:
        results = pool.map(run_single_calculation, calc_dirs, chunksize=1)

    successful_results = [r for r in results if r.startswith("SUCCESS")]
    failed_results = [r for r in results if not r.startswith("SUCCESS") and not r.startswith("SKIP")]
    skipped_results = [r for r in results if r.startswith("SKIP")]

    successful = len(successful_results)
    failed = len(failed_results)
    skipped = len(skipped_results)

    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed/3600:.2f} hours")
    print(f"Final results: {successful} successful, {failed} failed, {skipped} skipped out of {total_calcs} total")
    print(f"Average rate: {total_calcs/elapsed:.1f} calculations per second")

    if failed_results:
        print(f"\nFailed calculations ({len(failed_results)}):")
        for result in failed_results:
            print(f"  {result}")

    if skipped_results:
        print(f"\nSkipped calculations ({len(skipped_results)}):")
        for result in skipped_results[:20]:
            print(f"  {result}")
        if len(skipped_results) > 20:
            print(f"  ... and {len(skipped_results) - 20} more")

    return {
        'successful': successful,
        'failed': failed,
        'skipped': skipped,
        'total': total_calcs,
        'elapsed': elapsed,
        'results': results,
        'successful_results': successful_results,
        'failed_results': failed_results,
        'skipped_results': skipped_results,
    }

def write_summary(results: dict, output_file: str):
    successful = results['successful']
    failed = results['failed']
    skipped = results['skipped']
    total_calcs = results['total']
    elapsed = results['elapsed']
    failed_results = results['failed_results']
    skipped_results = results['skipped_results']

    with open(output_file, 'w') as f:
        f.write(f"DFTB+ Parallel Calculation Summary\n")
        f.write(f"Total calculations: {total_calcs}\n")
        f.write(f"Successful: {successful}\n")
        f.write(f"Failed: {failed}\n")
        f.write(f"Skipped: {skipped}\n")
        f.write(f"Runtime: {elapsed/3600:.2f} hours\n")
        f.write(f"Average rate: {total_calcs/elapsed:.1f} calc/s\n")

        f.write(f"\nAll calculations:\n")
        for result in sorted(results['results']):
            f.write(f"  {result}\n")

        if failed_results:
            f.write(f"\nFailed calculations ({len(failed_results)}):\n")
            for result in failed_results:
                f.write(f"  {result}\n")

        if skipped_results:
            f.write(f"\nSkipped calculations ({len(skipped_results)}):\n")
            for result in skipped_results:
                f.write(f"  {result}\n")
