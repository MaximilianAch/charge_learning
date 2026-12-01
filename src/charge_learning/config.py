import os
from pathlib import Path

ANGULAR_MOMENTUM = {
    'H': 's',
    'C': 'p',
    'N': 'p',
    'O': 'p',
    'P': 'd',
    'S': 'd',
    'F': 'p',
    'Cl': 'd',
    'Br': 'd',
    'I': 'd',
    'Ca': 'd',
    'K': 'd',
    'Mg': 'd',
    'Na': 'd',
    'Zn': 'd',
    'Cu': 'd',
    'Ni': 'd',
}

REPO_ROOT = Path(__file__).resolve().parents[2]
DFTB_PARAMS_DIR = Path(os.environ.get('DFTB_PARAMS_DIR', REPO_ROOT / 'dftb_params'))

SK_DIRS = {
    '3ob': f'{DFTB_PARAMS_DIR}/3ob/skfiles/',
    'mio': f'{DFTB_PARAMS_DIR}/mio/skfiles/',
    'PTBP': f'{DFTB_PARAMS_DIR}/PTBP_skfs/',
}

DEFAULT_NUM_PROCESSES = 71
DEFAULT_DFTB_EXE = 'dftb+'

def get_sk_dir(param_set: str) -> str:
    if param_set not in SK_DIRS:
        raise ValueError(f"Unknown parameter set: {param_set}. Available: {list(SK_DIRS.keys())}")
    return SK_DIRS[param_set]

def get_angular_momentum(element: str) -> str:
    if element not in ANGULAR_MOMENTUM:
        raise ValueError(f"Angular momentum not defined for element: {element}")
    return ANGULAR_MOMENTUM[element]
