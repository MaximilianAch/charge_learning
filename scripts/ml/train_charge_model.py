"""
Train SOAP+KRR or ACE+Ridge charge prediction models using JSON configuration.

Supports two descriptor types:
  - SOAP (Smooth Overlap of Atomic Positions) with Kernel Ridge Regression
  - ACE (Atomic Cluster Expansion) with Ridge Regression

Usage:
    python scripts/ml/train_soap_model.py configs/example_cuzno.json
    python scripts/ml/train_soap_model.py configs/example_qm9_C_DFT.json
    python scripts/ml/train_soap_model.py configs/example_qm9_H_ACE.json
"""
import argparse
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))

from charge_learning.ml import train_model, train_model_cv, TrainingConfig

def main():
    parser = argparse.ArgumentParser(
        description='Train element-specific charge prediction model (SOAP+KRR or ACE+Ridge) from JSON config',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Train on CuZnO dataset (SOAP):
    python scripts/ml/train_soap_model.py configs/example_cuzno.json

  Train on QM9 dataset (SOAP):
    python scripts/ml/train_soap_model.py configs/example_qm9_C_DFT.json

  Train on QM9 dataset (ACE):
    python scripts/ml/train_soap_model.py configs/example_qm9_H_ACE.json

  Train with grid search (ACE):
    python scripts/ml/train_soap_model.py configs/example_qm9_H_ACE_grid.json

See configs/ directory for example configuration files.
        """
    )

    parser.add_argument('config', type=str,
                       help='Path to JSON configuration file')

    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)

    try:
        config = TrainingConfig.from_json(str(config_path))

        target_elements = config.target_element if isinstance(config.target_element, list) else [config.target_element]
        subset_configs = config.subset if isinstance(config.subset, list) else [config.subset] * len(target_elements)

        print(f"\n{'='*70}")
        print(f"Training models for {len(target_elements)} element(s): {target_elements}")
        print(f"{'='*70}\n")

        for idx, (element, subset_config) in enumerate(zip(target_elements, subset_configs), 1):
            if len(target_elements) > 1:
                print(f"\n{'#'*70}")
                print(f"# Training model {idx}/{len(target_elements)}: Element {element}")
                if isinstance(config.subset, list):
                    print(f"# Subset sizes: train={subset_config.train_subset}, val={subset_config.val_subset}, test={subset_config.test_subset}")
                print(f"{'#'*70}\n")

            element_config = TrainingConfig(
                dataset=config.dataset,
                target_element=element,
                output_dir=config.output_dir,
                descriptor_type=config.descriptor_type,
                soap=config.soap,
                ace=config.ace,
                krr=config.krr,
                ridge=config.ridge,
                subset=subset_config,
                learning_curve=config.learning_curve,
                seed=config.seed,
                save_model=config.save_model,
                additional_pred=config.additional_pred,
            )

            element_start = time.time()
            if element_config.dataset.cv_splits_path is not None:
                train_model_cv(element_config)
            else:
                train_model(element_config)
            element_elapsed = time.time() - element_start

            fmt = f"{element_elapsed/60:.2f} min" if element_elapsed > 60 else f"{element_elapsed:.2f} s"
            print(f"\nTotal training time for {element}: {fmt}")

            if len(target_elements) > 1 and idx < len(target_elements):
                print(f"\n{'='*70}")
                print(f"Completed {element}. Moving to next element...")
                print(f"{'='*70}\n")

        if len(target_elements) > 1:
            print(f"\n{'='*70}")
            print(f"All {len(target_elements)} element models trained successfully!")
            print(f"Elements: {target_elements}")
            print(f"{'='*70}\n")

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
