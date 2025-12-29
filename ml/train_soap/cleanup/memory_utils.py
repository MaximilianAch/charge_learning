#!/usr/bin/env python3
"""
Memory management utilities for QM9 element-specific training scripts.
"""
import gc
import matplotlib.pyplot as plt

def emergency_cleanup(target_element=''):
    """Emergency memory cleanup function that can be called from any script"""
    print(f"\n=== Emergency Memory Cleanup ({target_element}) ===")
    try:
        # Variables that commonly need cleanup across all element scripts
        common_vars = [
            'soap_train', 'soap_val', 'atoms_train', 'atoms_val', 'model',
            'X_coords_train_filt', 'X_elements_train_filt', 'y_charges_train_filt',
            'X_coords_val_filt', 'X_elements_val_filt', 'y_charges_val_filt'
        ]

        # Element-specific variables
        element_vars = [
            f'X_train_{target_element}', f'y_train_{target_element}',
            f'X_val_{target_element}', f'y_val_{target_element}',
            f'y_pred_val_{target_element}'
        ]

        all_vars = common_vars + element_vars

        import sys
        current_module = sys.modules[__name__]

        for var_name in all_vars:
            try:
                if hasattr(current_module, var_name):
                    delattr(current_module, var_name)
                    print(f"Cleaned up {var_name}")
            except:
                pass  # Variable might not exist

        # Clear matplotlib figures
        plt.close('all')

        # Force garbage collection
        gc.collect()
        print("Emergency cleanup completed")

    except Exception as cleanup_error:
        print(f"Warning: Cleanup error occurred: {cleanup_error}")

def wrap_training_section(training_func, target_element=''):
    """
    Wrapper function that provides crash-resistant memory management for training sections.

    Args:
        training_func: Function containing the training logic
        target_element: Element symbol (H, C, N, O)
    """
    try:
        result = training_func()
        return result
    except MemoryError as e:
        print(f"\n❌ MEMORY ERROR: {e}")
        print("Training failed due to insufficient memory.")
        emergency_cleanup(target_element)
        raise
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("Training failed due to an error.")
        emergency_cleanup(target_element)
        raise
    finally:
        print(f"\n=== Final Memory Cleanup ({target_element}) ===")
        try:
            emergency_cleanup(target_element)
        except Exception as final_cleanup_error:
            print(f"Warning: Final cleanup error: {final_cleanup_error}")