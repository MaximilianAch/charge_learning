# Charge Learning

Machine learning framework for predicting initial atomic charges in DFTB+ simulations using SOAP descriptors and Kernel Ridge Regression (ACE descriptors with Ridge regression are also supported).

## Overview

This package implements a workflow to accelerate DFTB+ calculations by providing ML-predicted initial charges, improving SCC convergence speed and reliability.

## Installation

The project is managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Slater-Koster parameter files are not included. By default they are looked up in `dftb_params/` at the repository root (`dftb_params/3ob/skfiles/`, `dftb_params/mio/skfiles/`, `dftb_params/PTBP_skfs/`). Set `DFTB_PARAMS_DIR` to use a different location. DFTB+ must be available as `dftb+` on your `PATH`.

## Workflow

Template configuration files for every step are in [`examples/`](examples/). All paths in them are relative to the repository root and point to a placeholder dataset under `data/mydataset/`.

### 1. Charge Extraction

Extract atomic charges and geometries from finished DFTB+ calculations into an `.npz` dataset:

```bash
uv run python scripts/charge_extraction/extract_dftb_charges.py examples/extract_charges.json
```

### 2. Data Splitting

Generate reproducible train/validation/test splits:

```bash
uv run python scripts/ml/create_data_splits.py examples/splits.json
```

Supports fixed sizes or ratios, cross-validation splits, element exclusion and a minimum number of species per structure.

### 3. ML Model Training

Train element-specific SOAP+KRR models:

```bash
uv run python scripts/ml/train_charge_model.py examples/train_soap.json
```

The configuration specifies:
- Dataset paths and splits
- SOAP descriptor parameters (`r_cut`, `n_max`, `l_max`)
- KRR hyperparameters (`lambda_reg`, `sigma`, `kernel`), given as lists for a grid search on the validation set
- Target element(s) and output directory

Produces trained models, test set predictions and parity plots.

### 4. Charge Preparation

Combine element-specific test predictions into per-structure charges and write DFTB+ inputs:

```bash
uv run python scripts/prepare_dftb_ml_charges.py examples/ml_dftb.json
```

`input_mode` selects how inputs are built. `reference` copies `dftb_in.hsd` from `reference_calcs_dir` and inserts the ML charges, `template` writes a minimal input from scratch.

### 5. DFTB+ Execution

Run the DFTB+ calculations with ML initial charges in parallel:

```bash
uv run python scripts/run_ml_dftb_parallel.py examples/ml_dftb.json --num-processes 8
```

Reference calculations without ML charges can be run with `scripts/run_dftb_parallel.py <calcs_root>`.

### 6. SCC Analysis

Compare SCC cycle counts between ML-initialised and reference calculations:

```bash
uv run python scripts/scc_analysis/compare_scc_cycles_cli.py <ml_calcs_dir> <reference_calcs_dir>
```

## Package Structure

```
charge_learning/
├── src/charge_learning/          # Core library
│   ├── ml/                        # ML training (SOAP/ACE, KRR, data splits)
│   ├── config.py                  # Slater-Koster paths and DFTB+ defaults
│   ├── dftb_input.py              # DFTB+ input generation
│   ├── dftb_runner.py             # DFTB+ execution wrapper
│   ├── geometry.py                # Geometry utilities
│   └── convergence.py             # SCC convergence analysis
├── scripts/
│   ├── charge_extraction/         # Extract and compare charges
│   ├── ml/                        # Data splits and model training
│   ├── scc_analysis/              # SCC cycle statistics
│   ├── prepare_dftb_ml_charges.py # Prepare DFTB+ inputs with ML charges
│   └── run_ml_dftb_parallel.py    # Run DFTB+ with ML charges
└── examples/                      # Template configuration files
```

## Supported Datasets

- **QM9**: Small organic molecules (C, H, O, N, F)
- **SPICE dipeptides**
- **QMugs**: Drug-like molecules
- **NiO** and **LLZO**: Periodic oxide structures
- Custom datasets via `.npz` files produced by the extraction step

## Requirements

See `pyproject.toml` for dependencies. Key packages:
- `dscribe` - SOAP descriptors
- `scikit-learn` - Kernel Ridge Regression
- `ase` - Atomic structure handling
- `pyace`, `tensorpotential` - ACE descriptors
- `numpy`, `scipy`, `matplotlib`

## License

MIT, see [LICENSE](LICENSE).
