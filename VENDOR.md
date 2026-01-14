# Vendored Dependencies

This repository includes modified copies of the following external packages for academic non-commercial use.

## TensorPotential

- **Original Source**: https://github.com/ICAMS/TensorPotential
- **License**: Academic Software License (ASL) v1.0
- **Copyright**: Ruhr University Bochum
- **Modifications Made** (2026-01-14):
  - `setup.py`: Hardcoded version to '0.2.0+19.gfa5b8b0', added `python_requires='<3.14'`
  - `pyproject.toml`: Updated Python version constraint and dependencies

## python-ace (pacemaker)

- **Original Source**: https://github.com/ICAMS/python-ace
- **License**: Academic Software License (ASL) v1.0
- **Copyright**: Ruhr University Bochum
- **Modifications Made** (2026-01-14):
  - `setup.py`: [Document any modifications you made]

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

## Installation

The vendored packages are automatically installed as workspace members when you install the main package:

```bash
pip install -e .
```

or with uv:

```bash
uv pip install -e .
```

Both `tensorpotential` and `pyace` will be installed automatically from the vendored copies.
