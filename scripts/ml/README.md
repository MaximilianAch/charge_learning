# ML Training Scripts

Simple scripts for training SOAP+KRR charge prediction models using JSON configuration files.

All core logic is in `src/charge_learning/ml/` - these scripts are just thin wrappers for easy command-line usage.

## Quick Start

```bash
# Train on CuZnO dataset (hydrogen atoms)
PYENV_VERSION=chg_ml python scripts/ml/train_soap_model.py configs/example_cuzno_H.json

# Train on QM9 dataset (carbon atoms with DFT charges)
PYENV_VERSION=chg_ml python scripts/ml/train_soap_model.py configs/example_qm9_C_DFT.json
```

## Scripts

### `train_soap_model.py`
Main training script that reads parameters from JSON configuration files.

**Usage:**
```bash
PYENV_VERSION=chg_ml python scripts/ml/train_soap_model.py <path_to_config.json>
```

**Examples:**
```bash
# Use provided example configs
python scripts/ml/train_soap_model.py configs/example_cuzno_H.json
python scripts/ml/train_soap_model.py configs/example_qm9_C_DFT.json

# Use custom config
python scripts/ml/train_soap_model.py my_custom_config.json
```

See `configs/README.md` for detailed documentation on configuration file format and parameters

### `example_train_cuzno.py`
Example showing programmatic usage for CuZnO dataset.

**Usage:**
```bash
PYENV_VERSION=chg_ml python scripts/ml/example_train_cuzno.py
```

Edit the script to change target element or other parameters.

### `example_train_qm9.py`
Example showing programmatic usage for QM9 dataset.

**Usage:**
```bash
PYENV_VERSION=chg_ml python scripts/ml/example_train_qm9.py
```

Edit the script to change target element or other parameters.

## Programmatic Usage

You can also use the package directly in your own scripts:

```python
from charge_learning.ml import create_cuzno_config, train_model

# Create configuration
config = create_cuzno_config(target_element='H')

# Train model
train_model(config)
```

Or with custom configuration:

```python
from charge_learning.ml import (
    DatasetConfig, SOAPConfig, KRRConfig,
    TrainingConfig, train_model
)

# Create custom configuration
dataset = DatasetConfig(
    name='my_dataset',
    data_path='/path/to/data.npz',
    species=['Cu', 'Zn', 'O', 'C', 'H'],
    use_predefined_splits=False
)

config = TrainingConfig(
    dataset=dataset,
    target_element='H',
    output_dir='/path/to/output'
)

# Train model
train_model(config)
```

## Output Files

Models are saved to the configured output directory:

```
{output_dir}/
├── krr_model_{element}.pkl          # Trained model
├── plots/
│   └── predictions_{element}_{dataset}.png   # Visualization
└── test_predictions/
    └── test_predictions_{element}.pkl        # Test set predictions
```

## Adding New Datasets

To add support for a new dataset, create a config helper in `src/charge_learning/ml/config.py`:

```python
def create_mydataset_config(target_element: str = 'H') -> TrainingConfig:
    dataset = DatasetConfig(
        name='mydataset',
        data_path='/path/to/data.npz',
        species=['Element1', 'Element2', ...],
        use_predefined_splits=False
    )

    return TrainingConfig(
        dataset=dataset,
        target_element=target_element,
        output_dir='/path/to/output'
    )
```

Then add it to the script's choices and you're done!
