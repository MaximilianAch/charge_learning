# Charge Learning

Machine learning framework for predicting initial atomic charges in DFTB+ simulations using SOAP descriptors and Kernel Ridge Regression.

## Overview

This package implements a workflow to accelerate DFTB+ calculations by providing ML-predicted initial charges, improving SCC convergence speed and reliability.

## Workflow

### 1. Charge Extraction

Extract atomic charges from reference calculations to build training datasets:

```bash
python scripts/charge_extraction/extract_dftb_charges.py config.json
python scripts/charge_extraction/extract_aims_charges.py config.json
```

Creates `.npz` files containing molecular geometries, elements, and charges.

### 2. Data Splitting

Generate reproducible train/validation/test splits:

```bash
python scripts/ml/create_data_splits.py configs/split_configs/dataset_splits.json
```

Supports predefined splits for consistency across experiments and element exclusion (e.g., fluorine).

### 3. ML Model Training

Train element-specific SOAP+KRR models:

```bash
python scripts/ml/train_soap_model.py configs/example_qm9_C_DFT.json
```

Configuration specifies:
- Dataset paths and splits
- SOAP descriptor parameters (r_cut, n_max, l_max)
- KRR hyperparameters (lambda_reg, sigma, kernel)
- Target element and output directory

Produces trained models, predictions, and performance plots.

### 4. Charge Preparation

Combine element-specific predictions into molecular charges:

```bash
python scripts/prepare_dftb_ml_charges.py \
    --config configs/example_qm9_C_DFT.json \
    --predictions-dir models/qm9/ \
    --output-dir dftb_inputs/
```

Generates DFTB+ input files with ML-predicted initial charges for each test molecule.

### 5. DFTB+ Execution

Run parallel DFTB+ calculations with ML charges:

```bash
python scripts/run_ml_dftb_parallel.py \
    --dftb-dir dftb_inputs/ \
    --num-processes 71
```

Executes calculations in parallel and reports success/failure statistics.

## Package Structure

```
charge_learning/
├── src/charge_learning/          # Core library
│   ├── ml/                        # ML training (SOAP, KRR, data splits)
│   ├── dftb_input.py              # DFTB+ input generation
│   ├── dftb_runner.py             # DFTB+ execution wrapper
│   ├── geometry.py                # Geometry utilities
│   └── convergence.py             # SCC convergence analysis
├── scripts/                       # Execution scripts
│   ├── charge_extraction/         # Extract charges from calculations
│   ├── ml/                        # Train and validate models
│   └── prepare_dftb_ml_charges.py # Prepare DFTB+ inputs
├── configs/                       # JSON configuration files
│   ├── split_configs/             # Data split configurations
│   └── example_*.json             # Training configurations
└── data/                          # Datasets (not in repo)
```

## Supported Datasets

- **QM9**: Small organic molecules (C, H, O, N), multiple charge parameter sets
- **CuZnO**: Metal oxide nanoparticles and interfaces
- **NiO**: Nickel oxide structures
- Custom datasets via `.npz` format

## Requirements

See `pyproject.toml` for dependencies. Key packages:
- `dscribe` - SOAP descriptors
- `scikit-learn` - Kernel Ridge Regression
- `ase` - Atomic structure handling
- `numpy`, `scipy`, `matplotlib`

## Documentation

- `README_ML.md` - Detailed ML package documentation
- `configs/README.md` - Configuration file format
- `scripts/ml/README.md` - Training script usage
