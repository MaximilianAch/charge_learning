# Charge Learning Project

This repository contains scripts and data for learning atomic charges from quantum mechanical calculations using machine learning approaches.

## Project Structure

### QM9 Dataset (`qm9/`)
Complete workflow for processing the QM9 molecular dataset with DFTB+ calculations:

- **`dftb_batch/`** - Parallel DFTB+ calculation scripts
- **`data_processing/`** - Charge extraction and NPZ dataset creation
- **`analysis/`** - SCC convergence analysis and visualization
- **`examples/`** - Usage examples for loading the dataset

### First Calculations (`firstcalc/`)
Initial exploration and testing of DFTB+ calculations.

## Key Features

- **Parallel DFTB+ processing** of 133,885 QM9 molecules using 36 cores
- **Automatic charge extraction** from DFTB+ output files
- **ML-ready dataset** in NPZ format with padded and variable-length arrays
- **Comprehensive analysis** of SCC convergence behavior
- **Support for multiple elements** (C, H, N, O, F) using 3ob parameter set

## Quick Start

1. **Run DFTB+ calculations:**
   ```bash
   cd qm9/dftb_batch
   python3 run_batch_dftb_parallel.py
   ```

2. **Extract charges dataset:**
   ```bash
   cd qm9/data_processing
   python3 extract_charges_data.py
   ```

3. **Load dataset for ML:**
   ```python
   import numpy as np
   data = np.load('qm9/data_processing/qm9_charges_dataset.npz', allow_pickle=True)
   coordinates = data['coordinates_padded']  # (133885, 29, 3)
   charges = data['charges_padded']         # (133885, 29)
   elements = data['elements_padded']       # (133885, 29)
   ```

## Dataset Statistics

- **133,885 molecules** successfully processed (99.998% success rate)
- **2,407,753 atomic charges** extracted
- **Average 10.15 SCC cycles** for convergence
- **5 elements supported:** C, H, N, O, F
- **Mean charge:** 2.69 (range: 0.62 to 7.38)

## Requirements

- DFTB+ with 3ob parameter set
- Python 3.x with numpy, matplotlib
- ~36 CPU cores recommended for parallel processing

## Citation

If you use this dataset or code, please cite the relevant DFTB+ publications and parameter sets.