# Changelog

Changes in this fork compared with the [official distribution](https://github.com/BraiNEdarwin/brains-py) (version 1.0.2).

## 1.1.0.dev0 (unreleased)

### RNPU naming and output format
- New class `RNPU` in `brainspy.processors.rnpu`, replacing `DNPU`. Devices can have any number of activation electrodes and any number of readout electrodes (tested from 2 to 16 activation electrodes, and 1 to 3 readout electrodes).
- `DNPU` (in `brainspy.processors.dnpu`) still works as a deprecated alias of `RNPU` and shows a `FutureWarning`. Models saved with `DNPU` can still be loaded.
- The batch normalisation and convolution modules are now `RNPUBatchNorm` and `RNPUConv2d`. `DNPUBatchNorm` and `DNPUConv2d` still work as deprecated aliases. Both modules raise a clear error for devices with more than one readout electrode, which they do not support yet.
- The forward pass now always returns `(batch_size, node_no * readout_electrode_no)`, in both `'vec'` and `'for'` modes. Columns are grouped by node: first all readout electrodes of node 0, then all of node 1, and so on.
- New `RNPU.output_index(node, output)` gives the column of a given node and readout electrode. New `RNPU.get_readout_electrode_no()`.
- Documentation now uses "RNPU" throughout the package.

### Fixes in the forward pass
- `'vec'` mode (the default) returned `(batch_size, node_no, readout_electrode_no)` for devices with more than one readout electrode, unlike `'for'` mode. It now returns the same as `'for'`.
- `'vec'` mode on hardware returned the wrong shape with more than one node when plateaus were averaged, and mixed up columns when they were not averaged. It now gives the same layout as `'for'` mode. This was checked with a simulated device standing in for hardware, not yet on real hardware.

### Cleanup
- Removed the code paths for PyTorch older than 1.11 in `RNPU`, which can no longer run since PyTorch >= 2.6 is required. This also removes a PyTorch deprecation warning (`x.T` on tensors that are not 2D).
- The accuracy dataset (`brainspy.utils.performance.data`) refused exactly 10 points, although its message says at least 10 are required. It now accepts 10. This also made `tests/test_accuracy.py` fail at random when it picked 10 points.
- `tests/test_data.py::test_get_data_batch_size` could pick a batch size of 0, which is not allowed, and then fail at random. It now picks from 1.
- `tests/test_nn_model.py::test_init_random` failed at random (about one run in four), as it could pick sizes of 0, which are not allowed. Its error message wrongly blamed a lack of memory. It now picks sizes from 1, and the error message shows the real cause.
- The tests now use the new names (`RNPU`, `RNPUBatchNorm`, `RNPUConv2d`). `tests/test_dnpu.py` is now `tests/test_rnpu.py`. The old names are still tested in `tests/test_rnpu_sizes.py`.

### Fixes in the genetic algorithm
- `GeneticOptimizer.step` failed when `partition` was given as tensors (`ValueError: step must be greater than zero`). `genome_no` is now always a plain integer, which also removes a NumPy 2 deprecation warning.
- `GeneticOptimizer.step` now raises a clear `ValueError` when `criterion_pool` does not have one value per genome.

### Changed
- `RNPUBatchNorm.get_logged_variables()` returns the key `c_rnpu_output` instead of `c_dnpu_output`.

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
