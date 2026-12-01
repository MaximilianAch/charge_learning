# ML Training Scripts

Scripts for creating data splits and training element-specific charge prediction models (SOAP+KRR or ACE+Ridge) from JSON configuration files.

All core logic is in `src/charge_learning/ml/`. These scripts are thin command-line wrappers.

## Quick Start

```bash
uv run python scripts/ml/create_data_splits.py examples/splits.json
uv run python scripts/ml/train_charge_model.py examples/train_soap.json
```

## Scripts

### `create_data_splits.py`

Creates train/validation/test splits for an `.npz` charge dataset.

```bash
uv run python scripts/ml/create_data_splits.py <splits_config.json>
```

The config gives either `train_ratio`/`val_ratio`/`test_ratio` or `train_size`/`val_size`/`test_size`, or `n_cv_splits` for cross-validation splits. Optional keys are `seed`, `exclude_elements`, `min_species` and `split_name`. The splits are written to `<output_dir>/<split_name>/`.

### `train_charge_model.py`

Trains one model per target element and writes test set predictions.

```bash
uv run python scripts/ml/train_charge_model.py <training_config.json>
```

See `examples/train_soap.json` for the configuration format. When `lambda_reg` and `sigma` are lists, the best combination is selected on the validation set using `selection_metric`.

### `kill_processes.py`

Kills leftover joblib/loky worker processes after an interrupted parallel run.

## Programmatic Usage

```python
from charge_learning.ml import DatasetConfig, TrainingConfig, train_model

dataset = DatasetConfig(
    name='my_dataset',
    data_path='data/mydataset/charges_dftb.npz',
    species=['Ni', 'O'],
    use_predefined_splits=True,
    splits_path='data/mydataset/data_splits/example',
)

config = TrainingConfig(
    dataset=dataset,
    target_element='O',
    output_dir='data/mydataset/models/soap',
)

train_model(config)
```

A configuration can also be loaded from JSON with `TrainingConfig.from_json(path)`.

## Output Files

```
{output_dir}/
├── models/
│   └── krr_model_{element}.pkl                # Trained model (if save_model is true)
├── plots/
│   └── predictions_{element}_{dataset}.png    # Parity plot
└── test_predictions/
    └── test_predictions_{element}.pkl         # Test set predictions
```
