# Forked Dependencies

This project uses forked versions of external packages with modifications for Python 3.12 compatibility.

## TensorPotential

- **Original**: https://github.com/ICAMS/TensorPotential
- **Fork**: https://github.com/MaximilianAch/TensorPotential
- **License**: Academic Software License (ASL) v1.0
- **Copyright**: Ruhr University Bochum
- **Modifications**:
  - `setup.py`: Hardcoded version to '0.2.0+19.gfa5b8b0', added `python_requires='<3.14'`
  - `pyproject.toml`: Updated Python version constraint to `>=3.12,<3.14` and dependencies

## python-ace (pacemaker)

- **Original**: https://github.com/ICAMS/python-ace
- **Fork**: https://github.com/MaximilianAch/python-ace
- **License**: Academic Software License (ASL) v1.0
- **Copyright**: Ruhr University Bochum
- **Modifications**:
  - Modified for Python 3.12 compatibility

## License Compliance

Both packages are licensed under the Academic Software License (ASL) v1.0, which permits:
- ✅ Use for academic non-commercial research
- ✅ Modification and redistribution with source code
- ✅ Free distribution to academic users

ASL v1.0 requires:
- Keeping original LICENSE.md files intact
- Documenting modifications with prominent notices
- Licensing derivative works under ASL v1.0
- Academic non-commercial use only

**Important**: Commercial use requires separate licensing from ACEworks GmbH (contact@aceworks.works)

## Why Forked?

These packages are forked because:
1. PyPI versions don't support Python 3.12 (only Python 3.9 wheels available)
2. Modifications were needed for Python 3.12 compatibility
3. No source distributions available on PyPI

## Installation

The forked packages are automatically installed from GitHub when you install the main package:

```bash
uv pip install -e .
```

Both `tensorpotential` and `pyace` will be installed automatically from the GitHub forks.
