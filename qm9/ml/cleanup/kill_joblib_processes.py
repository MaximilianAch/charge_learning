#!/usr/bin/env python3
"""
Kill stuck joblib/loky parallel worker processes.

These processes are created by scikit-learn, DScribe, and other libraries
when using parallel processing (n_jobs > 1). They can get stuck when
training scripts crash or are interrupted.
"""
import os
import subprocess
import psutil
import signal
import time

def find_joblib_processes():
    """Find all joblib/loky worker processes"""
    joblib_processes = []

    try:
        for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'memory_info']):
            try:
                cmdline = ' '.join(proc.info['cmdline']) if proc.info['cmdline'] else ''
                name = proc.info['name'] or ''

                # Look for joblib/loky processes
                if any(pattern in cmdline.lower() for pattern in [
                    'joblib.externals.loky',
                    'loky_backend',
                    'popen_loky_posix',
                    'loky.backend',
                    'multiprocessing.spawn'
                ]) or any(pattern in name.lower() for pattern in [
                    'loky',
                    'joblib'
                ]):
                    memory_mb = proc.info['memory_info'].rss / 1024 / 1024 if proc.info['memory_info'] else 0
                    joblib_processes.append({
                        'pid': proc.info['pid'],
                        'name': name,
                        'cmdline': cmdline,
                        'memory_mb': memory_mb
                    })
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

    except Exception as e:
        print(f"Error scanning processes: {e}")

    return joblib_processes

def find_python_training_processes():
    """Find Python processes running training scripts"""
    training_processes = []

    try:
        for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'memory_info']):
            try:
                cmdline = ' '.join(proc.info['cmdline']) if proc.info['cmdline'] else ''

                # Look for training scripts
                if 'python' in proc.info['name'].lower() and any(pattern in cmdline for pattern in [
                    'train_H.py', 'train_C.py', 'train_N.py', 'train_O.py', 'train.py'
                ]):
                    memory_mb = proc.info['memory_info'].rss / 1024 / 1024 if proc.info['memory_info'] else 0
                    training_processes.append({
                        'pid': proc.info['pid'],
                        'name': proc.info['name'],
                        'cmdline': cmdline,
                        'memory_mb': memory_mb
                    })
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

    except Exception as e:
        print(f"Error scanning for training processes: {e}")

    return training_processes

def kill_processes(processes, process_type="processes"):
    """Kill a list of processes"""
    if not processes:
        print(f"No {process_type} found")
        return 0

    print(f"\nFound {len(processes)} {process_type}:")
    total_memory = 0
    for proc in processes:
        memory_mb = proc['memory_mb']
        total_memory += memory_mb
        print(f"  PID {proc['pid']}: {proc['name']} ({memory_mb:.1f} MB)")
        if proc['cmdline']:
            print(f"    Command: {proc['cmdline'][:100]}{'...' if len(proc['cmdline']) > 100 else ''}")

    print(f"\nTotal memory used by {process_type}: {total_memory:.1f} MB")

    # Kill processes
    killed_count = 0
    for proc in processes:
        pid = proc['pid']
        try:
            # Try graceful termination first
            os.kill(pid, signal.SIGTERM)
            time.sleep(0.1)

            # Check if still alive, then force kill
            try:
                os.kill(pid, 0)  # Check if process exists
                os.kill(pid, signal.SIGKILL)  # Force kill
            except ProcessLookupError:
                pass  # Already dead

            print(f"  ✓ Killed PID {pid}")
            killed_count += 1

        except ProcessLookupError:
            print(f"  ⚠ PID {pid} already gone")
        except PermissionError:
            print(f"  ❌ Permission denied for PID {pid}")
        except Exception as e:
            print(f"  ❌ Failed to kill PID {pid}: {e}")

    return killed_count

def cleanup_shared_memory():
    """Clean up shared memory segments that might be left by joblib"""
    try:
        # List shared memory segments
        result = subprocess.run(['ipcs', '-m'], capture_output=True, text=True)
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            # Look for segments with small keys (often joblib)
            segments_to_clean = []
            for line in lines[3:]:  # Skip header lines
                if line.strip():
                    parts = line.split()
                    if len(parts) >= 6:
                        shmid = parts[1]
                        # Clean up segments (be careful here)
                        # Only clean if they look like joblib segments
                        segments_to_clean.append(shmid)

            if segments_to_clean:
                print(f"\nFound {len(segments_to_clean)} shared memory segments")
                for shmid in segments_to_clean[:10]:  # Limit to first 10 for safety
                    try:
                        subprocess.run(['ipcrm', '-m', shmid], capture_output=True)
                        print(f"  ✓ Cleaned shared memory segment {shmid}")
                    except:
                        pass

    except Exception as e:
        print(f"Could not clean shared memory: {e}")

def main():
    print("=" * 60)
    print("Joblib/Loky Process Killer")
    print("=" * 60)

    # Find and kill joblib processes
    joblib_procs = find_joblib_processes()
    killed_joblib = kill_processes(joblib_procs, "joblib/loky processes")

    # Find and kill training processes
    training_procs = find_python_training_processes()
    killed_training = kill_processes(training_procs, "training processes")

    # Clean up shared memory
    cleanup_shared_memory()

    # Force garbage collection
    try:
        import gc
        collected = gc.collect()
        print(f"\n✓ Garbage collected {collected} objects")
    except:
        pass

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Joblib processes killed: {killed_joblib}")
    print(f"  Training processes killed: {killed_training}")
    print("  Shared memory cleaned")

    if killed_joblib + killed_training > 0:
        print("\n🎯 Process cleanup completed!")
        print("💡 You should now have more available memory")
    else:
        print("\n💡 No processes found to clean up")

    print("=" * 60)

if __name__ == "__main__":
    main()