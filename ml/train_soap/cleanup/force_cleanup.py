#!/usr/bin/env python3
"""
Simple emergency memory cleanup script.

This is a minimal, fast cleanup script that can be run when training fails.
"""
import gc
import os
import subprocess
import sys

def emergency_cleanup():
    """Fast emergency cleanup"""
    print("🚨 Emergency Memory Cleanup")

    # Clear matplotlib if imported
    try:
        import matplotlib.pyplot as plt
        plt.close('all')
        print("✓ Cleared matplotlib")
    except:
        pass

    # Force garbage collection
    collected = gc.collect()
    print(f"✓ Garbage collected {collected} objects")

    # Clear __pycache__
    try:
        import shutil
        for root, dirs, files in os.walk('.'):
            if '__pycache__' in dirs:
                shutil.rmtree(os.path.join(root, '__pycache__'))
        print("✓ Cleared __pycache__")
    except:
        pass

    # Show memory usage if possible
    try:
        import psutil
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / 1024 / 1024
        print(f"✓ Current memory: {memory_mb:.1f} MB")
    except:
        pass

def kill_training_processes():
    """Kill other training processes and joblib workers"""
    try:
        # Kill any running training scripts
        subprocess.run(['pkill', '-f', 'train_[HCNO].py'], capture_output=True)
        print("✓ Killed training processes")
    except:
        print("⚠ Could not kill training processes")

    try:
        # Kill stuck joblib/loky processes
        subprocess.run(['pkill', '-f', 'joblib.externals.loky'], capture_output=True)
        subprocess.run(['pkill', '-f', 'popen_loky_posix'], capture_output=True)
        print("✓ Killed joblib worker processes")
    except:
        print("⚠ Could not kill joblib processes")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == '--kill':
        kill_training_processes()

    emergency_cleanup()
    print("🎯 Emergency cleanup complete!")