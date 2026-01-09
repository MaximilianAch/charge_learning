#!/usr/bin/env python3
import json
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union
from pathlib import Path
from itertools import product

@dataclass
class DatasetConfig:
    name: str
    data_path: str
    species: List[str]
    use_predefined_splits: bool = False
    splits_path: Optional[str] = None
    split_dir: Optional[str] = None
    param_label: Optional[str] = None
    train_val_test_ratio: List[float] = field(default_factory=lambda: [0.7, 0.15, 0.15])

    def __post_init__(self):
        if self.use_predefined_splits:
            if self.splits_path is None and self.split_dir is None:
                raise ValueError("Either splits_path or split_dir required when use_predefined_splits=True")
            if self.splits_path is None and self.split_dir is not None:
                if self.name == 'qm9':
                    base_dir = Path('/home/achmaxim/Research/charge_learning/data/qm9/data_splits')
                    self.splits_path = str(base_dir / self.split_dir)
                else:
                    raise ValueError("split_dir is deprecated. Use splits_path instead for non-QM9 datasets")

@dataclass
class SOAPConfig:
    r_cut: float = 6.0
    n_max: int = 8
    l_max: int = 6
    n_jobs: int = 70

@dataclass
class KRRConfig:
    lambda_reg: Union[float, List[float]] = 1e-6
    sigma: Union[float, List[float]] = 1e-6
    kernel: str = 'rbf'
    selection_metric: str = 'rmse'

    def __post_init__(self):
        self._validate_param('lambda_reg', self.lambda_reg)
        self._validate_param('sigma', self.sigma)
        if self.selection_metric.lower() not in ['mae', 'rmse']:
            raise ValueError(f"selection_metric must be 'mae' or 'rmse', got '{self.selection_metric}'")

    def _validate_param(self, name: str, value: Union[float, List[float]]):
        if isinstance(value, (int, float)):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        elif isinstance(value, list):
            if not value:
                raise ValueError(f"{name} list cannot be empty")
            if not all(isinstance(v, (int, float)) and v > 0 for v in value):
                raise ValueError(f"All {name} values must be positive numbers")
        else:
            raise TypeError(f"{name} must be float or List[float], got {type(value)}")

    def is_grid_search(self) -> bool:
        return isinstance(self.lambda_reg, list) or isinstance(self.sigma, list)

    def get_grid_params(self) -> List[tuple]:
        lambda_values = self.lambda_reg if isinstance(self.lambda_reg, list) else [self.lambda_reg]
        sigma_values = self.sigma if isinstance(self.sigma, list) else [self.sigma]
        return list(product(lambda_values, sigma_values))

@dataclass
class SubsetConfig:
    train_subset: Optional[int] = None
    val_subset: Optional[int] = None
    test_subset: Optional[int] = None

@dataclass
class LearningCurveConfig:
    enabled: bool = False
    train_sizes: List[int] = field(default_factory=list)

    def __post_init__(self):
        if self.enabled and not self.train_sizes:
            raise ValueError("train_sizes must be specified when learning_curve is enabled")
        if self.enabled:
            if not all(isinstance(size, int) and size > 0 for size in self.train_sizes):
                raise ValueError("All train_sizes must be positive integers")

@dataclass
class TrainingConfig:
    dataset: DatasetConfig
    target_element: Union[str, List[str]]
    output_dir: str
    soap: SOAPConfig = field(default_factory=SOAPConfig)
    krr: KRRConfig = field(default_factory=KRRConfig)
    subset: Union[SubsetConfig, List[SubsetConfig]] = field(default_factory=SubsetConfig)
    learning_curve: LearningCurveConfig = field(default_factory=LearningCurveConfig)
    seed: int = 42

    def __post_init__(self):
        target_elements = self.target_element if isinstance(self.target_element, list) else [self.target_element]
        subset_configs = self.subset if isinstance(self.subset, list) else [self.subset]

        if isinstance(self.subset, list) and isinstance(self.target_element, list):
            if len(self.subset) != len(self.target_element):
                raise ValueError(
                    f"Length of subset list ({len(self.subset)}) must match "
                    f"length of target_element list ({len(self.target_element)})"
                )
        elif isinstance(self.subset, list) and not isinstance(self.target_element, list):
            raise ValueError("subset cannot be a list when target_element is a single string")

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainingConfig':
        dataset = DatasetConfig(**config_dict['dataset'])
        soap = SOAPConfig(**config_dict.get('soap', {}))
        krr = KRRConfig(**config_dict.get('krr', {}))

        subset_data = config_dict.get('subset', {})
        if isinstance(subset_data, list):
            subset = [SubsetConfig(**s) for s in subset_data]
        else:
            subset = SubsetConfig(**subset_data)

        learning_curve = LearningCurveConfig(**config_dict.get('learning_curve', {}))

        return cls(
            dataset=dataset,
            target_element=config_dict['target_element'],
            output_dir=config_dict['output_dir'],
            soap=soap,
            krr=krr,
            subset=subset,
            learning_curve=learning_curve,
            seed=config_dict.get('seed', 42)
        )

    @classmethod
    def from_json(cls, json_path: str) -> 'TrainingConfig':
        with open(json_path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    def to_dict(self) -> Dict[str, Any]:
        if isinstance(self.subset, list):
            subset_dict = [
                {
                    'train_subset': s.train_subset,
                    'val_subset': s.val_subset,
                    'test_subset': s.test_subset
                }
                for s in self.subset
            ]
        else:
            subset_dict = {
                'train_subset': self.subset.train_subset,
                'val_subset': self.subset.val_subset,
                'test_subset': self.subset.test_subset
            }

        return {
            'dataset': {
                'name': self.dataset.name,
                'data_path': self.dataset.data_path,
                'species': self.dataset.species,
                'use_predefined_splits': self.dataset.use_predefined_splits,
                'splits_path': self.dataset.splits_path,
                'split_dir': self.dataset.split_dir,
                'param_label': self.dataset.param_label,
                'train_val_test_ratio': self.dataset.train_val_test_ratio
            },
            'target_element': self.target_element,
            'output_dir': self.output_dir,
            'soap': {
                'r_cut': self.soap.r_cut,
                'n_max': self.soap.n_max,
                'l_max': self.soap.l_max,
                'n_jobs': self.soap.n_jobs
            },
            'krr': {
                'lambda_reg': self.krr.lambda_reg,
                'sigma': self.krr.sigma,
                'kernel': self.krr.kernel,
                'selection_metric': self.krr.selection_metric
            },
            'subset': subset_dict,
            'learning_curve': {
                'enabled': self.learning_curve.enabled,
                'train_sizes': self.learning_curve.train_sizes
            },
            'seed': self.seed
        }

    def save_json(self, json_path: str):
        with open(json_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
