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
    cv_splits_path: Optional[str] = None
    split_dir: Optional[str] = None
    param_label: Optional[str] = None
    train_val_test_ratio: Optional[List[float]] = None
    periodic: bool = False

    def __post_init__(self):
        if self.use_predefined_splits:
            if self.splits_path is None and self.split_dir is None:
                raise ValueError("Either splits_path or split_dir required when use_predefined_splits=True")
            if self.splits_path is None and self.split_dir is not None:
                if self.name == 'qm9':
                    from charge_learning.config import REPO_ROOT
                    base_dir = REPO_ROOT / 'data' / 'qm9' / 'data_splits'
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
class ACEConfig:
    r_cut: float = 6.0
    nradmax_by_orders: List[int] = field(default_factory=lambda: [20, 5, 3, 1])
    lmax_by_orders: List[int] = field(default_factory=lambda: [0, 3, 2, 1])
    nradbase: int = 10
    radbase: str = 'ChebPow'
    radparameters: List[float] = field(default_factory=lambda: [5.25])
    n_workers: int = 4

@dataclass
class KRRConfig:
    lambda_reg: Union[float, List[float]] = 1e-6
    sigma: Union[float, List[float]] = 1e-6
    kernel: str = 'rbf'
    selection_metric: str = 'rmse'
    normalize: bool = True
    centre: bool = True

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
class RidgeConfig:
    alpha: Union[float, List[float]] = 1e-5
    fit_intercept: bool = False
    selection_metric: str = 'rmse'

    def __post_init__(self):
        self._validate_param('alpha', self.alpha)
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
        return isinstance(self.alpha, list)

    def get_grid_params(self) -> List[float]:
        return self.alpha if isinstance(self.alpha, list) else [self.alpha]

@dataclass
class SubsetConfig:
    train_subset: Optional[int] = None
    train_subset_atoms: Optional[int] = None
    val_subset: Optional[int] = None
    test_subset: Optional[int] = None

@dataclass
class AdditionalPredConfig:
    data_path: str
    splits_path: str

@dataclass
class LearningCurveConfig:
    enabled: bool = False
    train_sizes: List[int] = field(default_factory=list)
    train_sizes_in_atoms: bool = False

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
    descriptor_type: str = 'soap'
    soap: Optional[SOAPConfig] = None
    ace: Optional[ACEConfig] = None
    krr: Optional[KRRConfig] = None
    ridge: Optional[RidgeConfig] = None
    subset: Union[SubsetConfig, List[SubsetConfig]] = field(default_factory=SubsetConfig)
    learning_curve: LearningCurveConfig = field(default_factory=LearningCurveConfig)
    seed: int = 42
    skip_test_eval: bool = False
    save_model: bool = True
    additional_pred: Optional['AdditionalPredConfig'] = None

    def __post_init__(self):
        if self.descriptor_type not in ['soap', 'ace']:
            raise ValueError(f"descriptor_type must be 'soap' or 'ace', got '{self.descriptor_type}'")

        if self.descriptor_type == 'soap':
            if self.soap is None:
                self.soap = SOAPConfig()
            if self.krr is None:
                self.krr = KRRConfig()
        elif self.descriptor_type == 'ace':
            if self.ace is None:
                self.ace = ACEConfig()
            if self.ridge is None:
                self.ridge = RidgeConfig()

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
        descriptor_type = config_dict.get('descriptor_type', 'soap')

        soap = SOAPConfig(**config_dict['soap']) if 'soap' in config_dict else None
        ace = ACEConfig(**config_dict['ace']) if 'ace' in config_dict else None
        krr = KRRConfig(**config_dict['krr']) if 'krr' in config_dict else None
        ridge = RidgeConfig(**config_dict['ridge']) if 'ridge' in config_dict else None

        subset_data = config_dict.get('subset', {})
        if isinstance(subset_data, list):
            subset = [SubsetConfig(**s) for s in subset_data]
        else:
            subset = SubsetConfig(**subset_data)

        learning_curve = LearningCurveConfig(**config_dict.get('learning_curve', {}))

        additional_pred_data = config_dict.get('additional_pred')
        additional_pred = AdditionalPredConfig(**additional_pred_data) if additional_pred_data else None

        return cls(
            dataset=dataset,
            target_element=config_dict['target_element'],
            output_dir=config_dict['output_dir'],
            descriptor_type=descriptor_type,
            soap=soap,
            ace=ace,
            krr=krr,
            ridge=ridge,
            subset=subset,
            learning_curve=learning_curve,
            seed=config_dict.get('seed', 42),
            save_model=config_dict.get('save_model', True),
            additional_pred=additional_pred,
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
                    'train_subset_atoms': s.train_subset_atoms,
                    'val_subset': s.val_subset,
                    'test_subset': s.test_subset
                }
                for s in self.subset
            ]
        else:
            subset_dict = {
                'train_subset': self.subset.train_subset,
                'train_subset_atoms': self.subset.train_subset_atoms,
                'val_subset': self.subset.val_subset,
                'test_subset': self.subset.test_subset
            }

        result = {
            'dataset': {
                'name': self.dataset.name,
                'data_path': self.dataset.data_path,
                'species': self.dataset.species,
                'periodic': self.dataset.periodic,
                'use_predefined_splits': self.dataset.use_predefined_splits,
                'splits_path': self.dataset.splits_path,
                'cv_splits_path': self.dataset.cv_splits_path,
                'split_dir': self.dataset.split_dir,
                'param_label': self.dataset.param_label,
                'train_val_test_ratio': self.dataset.train_val_test_ratio
            },
            'target_element': self.target_element,
            'output_dir': self.output_dir,
            'descriptor_type': self.descriptor_type,
            'subset': subset_dict,
            'learning_curve': {
                'enabled': self.learning_curve.enabled,
                'train_sizes': self.learning_curve.train_sizes
            },
            'seed': self.seed,
            'save_model': self.save_model
        }

        if self.additional_pred is not None:
            result['additional_pred'] = {
                'data_path': self.additional_pred.data_path,
                'splits_path': self.additional_pred.splits_path,
            }

        if self.soap is not None:
            result['soap'] = {
                'r_cut': self.soap.r_cut,
                'n_max': self.soap.n_max,
                'l_max': self.soap.l_max,
                'n_jobs': self.soap.n_jobs
            }

        if self.ace is not None:
            result['ace'] = {
                'r_cut': self.ace.r_cut,
                'nradmax_by_orders': self.ace.nradmax_by_orders,
                'lmax_by_orders': self.ace.lmax_by_orders,
                'nradbase': self.ace.nradbase,
                'radbase': self.ace.radbase,
                'radparameters': self.ace.radparameters,
                'n_workers': self.ace.n_workers
            }

        if self.krr is not None:
            result['krr'] = {
                'lambda_reg': self.krr.lambda_reg,
                'sigma': self.krr.sigma,
                'kernel': self.krr.kernel,
                'selection_metric': self.krr.selection_metric,
                'normalize': self.krr.normalize,
                'centre': self.krr.centre
            }

        if self.ridge is not None:
            result['ridge'] = {
                'alpha': self.ridge.alpha,
                'fit_intercept': self.ridge.fit_intercept,
                'selection_metric': self.ridge.selection_metric
            }

        return result

    def save_json(self, json_path: str):
        with open(json_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
