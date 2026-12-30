# Changelog

Changes in this fork compared with the [official distribution](https://github.com/BraiNEdarwin/brains-py) (version 1.0.2).

## 1.1.0.dev0 (unreleased)

### Packaging
- Replaced `setup.py`, `setup.cfg` and `requirements.txt` with a single `pyproject.toml`.
- Requires Python 3.11 or newer. Tested on Python 3.11 to 3.13.
- Updated dependencies to current versions: PyTorch >= 2.6, NumPy >= 1.26 (NumPy 2 supported), PyYAML >= 6, nidaqmx >= 1.0.
- `pywin32` is now only installed on Windows.
- Removed unused dependencies: `torchvision` and `unittest2`.
- Test tools are now an optional extra: `pip install -e ".[dev]"`.

### Continuous integration
- Replaced CircleCI with GitHub Actions. Tests run on Linux (Python 3.11, 3.12, 3.13) and Windows (Python 3.12).

### Fixes
- `gd.train` failed to return the best model with PyTorch >= 2.6, because `torch.load` no longer unpickles whole models by default. It now restores the best weights from `best_training_data.pickle` into the trained model.
- Docstrings in `gd.py` and `ga.py` now explain that loading a saved whole model (`best_model_raw.pt`, `model_raw.pt`) needs `torch.load(..., weights_only=False)` with PyTorch >= 2.6.
- Tests: replaced `assertEquals`, which was removed in Python 3.12, with `assertEqual`.

### Documentation
- README: describes this fork, uses the term RNPU, and adds Kareem et al. (2026) to the publications.
- Read the Docs configuration updated to Ubuntu 24.04 and Python 3.12, installing the package from `pyproject.toml`.
