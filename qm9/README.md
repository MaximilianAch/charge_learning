# QM9 DFTB+ Charges Dataset

This directory contains scripts and data for running DFTB+ calculations on the QM9 dataset and extracting atomic charges for machine learning.

## Directory Structure

```
qm9/
├── README.md                    # This file
├── 3ob/                        # DFTB 3ob parameter set
├── calcs/                      # Individual DFTB+ calculations
│   ├── calc_1/
│   ├── calc_2/
│   └── ...
├── dftb_batch/                 # Batch processing scripts
│   ├── run_batch_dftb_parallel.py  # Main parallel DFTB+ runner
│   ├── dftb_template.hsd           # DFTB+ input template
│   └── batch_summary.txt           # Processing summary
├── data_processing/            # Data extraction and processing
│   ├── extract_charges_data.py     # Extract charges to NPZ format
│   ├── test_charge_fix.py          # Test charge extraction
│   ├── qm9_charges_dataset.npz     # Main dataset file
│   └── dataset_summary.txt         # Dataset statistics
├── analysis/                   # Analysis scripts and results
│   ├── analyze_scc_cycles.py       # SCC convergence analysis
│   ├── scc_cycles_histogram.png    # SCC cycles distribution
│   └── scc_cycles_data.txt         # SCC cycles statistics
└── examples/                   # Example usage scripts
    └── load_charges_example.py     # How to load the dataset
```

## Usage

### 1. Run DFTB+ Calculations
```bash
cd dftb_batch
nohup python3 run_batch_dftb_parallel.py > dftb_batch.log 2>&1 &
```

### 2. Extract Charges Dataset
```bash
cd data_processing
python3 extract_charges_data.py
```

### 3. Load Dataset for ML
```bash
cd examples
python3 load_charges_example.py
```

### 4. Analyze Results
```bash
cd analysis
python3 analyze_scc_cycles.py
```

## Dataset Format

The `qm9_charges_dataset.npz` file contains:
- `coordinates_padded`: Molecular coordinates (133885, 29, 3)
- `charges_padded`: Atomic charges (133885, 29)
- `elements_padded`: Element types as integers (133885, 29)
- `n_atoms`: Number of atoms per molecule (133885,)
- `all_elements`: Variable-length element lists
- `all_coordinates`: Variable-length coordinate arrays
- `all_charges`: Variable-length charge arrays
- `mol_ids`: QM9 molecule IDs

## Requirements

- DFTB+ with 3ob parameter set
- Python with numpy, matplotlib
- ~36 CPU cores for parallel processing