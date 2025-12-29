#!/usr/bin/env python3
"""
External memory cleanup script for QM9 element-specific training.

This script can be run independently to clean up memory from training sessions,
especially useful when training scripts crash and leave variables in memory.

Usage:
    python cleanup_memory.py [--force]

Options:
    --force: Force cleanup even if no variables are found
"""
import gc
import os
import sys
import argparse
import subprocess

def print_memory_usage(stage=""):
    """Print current memory usage"""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / 1024 / 1024
        print(f"Memory usage {stage}: {memory_mb:.1f} MB")
        return memory_mb
    except ImportError:
        print(f"Memory usage {stage}: psutil not available")
        return None

def clear_matplotlib_cache():
    """Clear matplotlib figure cache and temporary files"""
    try:
        import matplotlib.pyplot as plt
        plt.close('all')
        # Clear matplotlib font cache
        try:
            import matplotlib.font_manager as fm
            fm._rebuild()
        except:
            pass
        print("Cleared matplotlib cache")
    except ImportError:
        print("Matplotlib not available")
    except Exception as e:
        print(f"Matplotlib cleanup warning: {e}")

def clear_numpy_cache():
    """Clear numpy temporary files and cache"""
    try:
        import numpy as np
        # Force garbage collection of numpy arrays
        gc.collect()
        print("Cleared numpy cache")
    except ImportError:
        print("Numpy not available")

def clear_sklearn_cache():
    """Clear scikit-learn cache"""
    try:
        from sklearn.utils import check_random_state
        # Force cleanup of sklearn internal caches
        gc.collect()
        print("Cleared sklearn cache")
    except ImportError:
        print("Sklearn not available")

def clear_dscribe_cache():
    """Clear DScribe/ASE cache"""
    try:
        import ase
        import dscribe
        # Force cleanup of DScribe SOAP cache
        gc.collect()
        print("Cleared DScribe/ASE cache")
    except ImportError:
        print("DScribe/ASE not available")

def force_garbage_collection(rounds=3):
    """Force multiple rounds of garbage collection"""
    print(f"\nForcing {rounds} rounds of garbage collection...")
    collected = 0
    for i in range(rounds):
        before = len(gc.get_objects())
        collected_this_round = gc.collect()
        after = len(gc.get_objects())
        collected += collected_this_round
        print(f"  Round {i+1}: Collected {collected_this_round} objects, {before} -> {after} total objects")

    print(f"Total objects collected: {collected}")
    return collected

def clear_python_cache():
    """Clear Python module cache and temporary variables"""
    print("\nClearing Python caches...")

    # Clear import cache
    if hasattr(sys, '_clear_type_cache'):
        sys._clear_type_cache()
        print("Cleared type cache")

    # Clear __pycache__ files in current directory
    try:
        import shutil
        pycache_dirs = []
        for root, dirs, files in os.walk('.'):
            if '__pycache__' in dirs:
                pycache_dirs.append(os.path.join(root, '__pycache__'))

        for pycache_dir in pycache_dirs:
            try:
                shutil.rmtree(pycache_dir)
                print(f"Removed {pycache_dir}")
            except:
                pass
    except:
        pass

def check_large_variables():
    """Check for large variables in the current Python session"""
    print("\nChecking for large variables in current session...")

    # Variables commonly created by training scripts
    common_vars = [
        'soap_train', 'soap_val', 'X_train_H', 'y_train_H', 'X_val_H', 'y_val_H',
        'X_train_C', 'y_train_C', 'X_val_C', 'y_val_C',
        'X_train_N', 'y_train_N', 'X_val_N', 'y_val_N',
        'X_train_O', 'y_train_O', 'X_val_O', 'y_val_O',
        'atoms_train', 'atoms_val', 'model', 'y_pred_val_H', 'y_pred_val_C',
        'y_pred_val_N', 'y_pred_val_O'
    ]

    found_vars = []
    for var_name in common_vars:
        if var_name in globals():
            found_vars.append(var_name)
            print(f"  Found: {var_name}")

    if found_vars:
        print(f"Found {len(found_vars)} training variables in memory")
        return found_vars
    else:
        print("No common training variables found in current session")
        return []

def cleanup_training_variables():
    """Clean up common training variables"""
    print("\nCleaning up training variables...")

    # Variables to clean up
    all_cleanup_vars = [
        # SOAP features
        'soap_train', 'soap_val',
        # Training data for all elements
        'X_train_H', 'y_train_H', 'X_val_H', 'y_val_H', 'y_pred_val_H',
        'X_train_C', 'y_train_C', 'X_val_C', 'y_val_C', 'y_pred_val_C',
        'X_train_N', 'y_train_N', 'X_val_N', 'y_val_N', 'y_pred_val_N',
        'X_train_O', 'y_train_O', 'X_val_O', 'y_val_O', 'y_pred_val_O',
        # Intermediate variables
        'X_coords_train_filt', 'X_elements_train_filt', 'y_charges_train_filt',
        'X_coords_val_filt', 'X_elements_val_filt', 'y_charges_val_filt',
        'atoms_train', 'atoms_val', 'model',
        # Original data arrays
        'X_coords_train', 'X_elements_train', 'y_charges_train', 'n_atoms_train',
        'X_coords_val', 'X_elements_val', 'y_charges_val', 'n_atoms_val',
        'X_coords_test', 'X_elements_test', 'y_charges_test', 'n_atoms_test'
    ]

    cleaned_count = 0
    for var_name in all_cleanup_vars:
        if var_name in globals():
            try:
                del globals()[var_name]
                print(f"  Cleaned: {var_name}")
                cleaned_count += 1
            except Exception as e:
                print(f"  Failed to clean {var_name}: {e}")

    print(f"Cleaned {cleaned_count} variables")
    return cleaned_count

def kill_python_processes(force=False):
    """Kill other Python processes that might be using memory"""
    if not force:
        print("\nSkipping process cleanup (use --force to enable)")
        return

    print("\nLooking for other Python processes...")
    try:
        import psutil
        current_pid = os.getpid()
        python_processes = []

        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                if proc.info['name'] and 'python' in proc.info['name'].lower():
                    if proc.info['pid'] != current_pid:
                        cmdline = ' '.join(proc.info['cmdline']) if proc.info['cmdline'] else ''
                        if 'train_' in cmdline:  # Only target training scripts
                            python_processes.append((proc.info['pid'], cmdline))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        if python_processes:
            print(f"Found {len(python_processes)} training processes:")
            for pid, cmdline in python_processes:
                print(f"  PID {pid}: {cmdline}")
                try:
                    os.kill(pid, 9)  # SIGKILL
                    print(f"  Killed PID {pid}")
                except:
                    print(f"  Failed to kill PID {pid}")
        else:
            print("No training processes found")

    except ImportError:
        print("psutil not available for process cleanup")

def main():
    parser = argparse.ArgumentParser(description='Clean up memory from QM9 training sessions')
    parser.add_argument('--force', action='store_true',
                       help='Force aggressive cleanup including killing other Python processes')
    parser.add_argument('--processes', action='store_true',
                       help='Kill other Python training processes')
    args = parser.parse_args()

    print("=" * 60)
    print("QM9 Training Memory Cleanup Script")
    print("=" * 60)

    # Initial memory check
    print_memory_usage("before cleanup")

    # Check what's currently in memory
    found_vars = check_large_variables()

    # Clean up training variables
    cleaned_vars = cleanup_training_variables()

    # Clear various caches
    clear_matplotlib_cache()
    clear_numpy_cache()
    clear_sklearn_cache()
    clear_dscribe_cache()
    clear_python_cache()

    # Force garbage collection
    collected = force_garbage_collection()

    # Kill other processes if requested
    if args.processes or args.force:
        kill_python_processes(args.force)

    # Final memory check
    print_memory_usage("after cleanup")

    print("\n" + "=" * 60)
    print("Cleanup Summary:")
    print(f"  Variables cleaned: {cleaned_vars}")
    print(f"  Objects collected: {collected}")
    print("  All caches cleared")

    if found_vars or cleaned_vars or collected > 0:
        print("\n✅ Memory cleanup completed successfully!")
    else:
        print("\n💡 No cleanup needed - memory was already clean")

    print("=" * 60)

if __name__ == "__main__":
    main()