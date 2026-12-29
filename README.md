# brains-py (personal fork) [![Tools](https://img.shields.io/badge/brainspy-smg-darkblue.svg)](https://github.com/BraiNEdarwin/brainspy-smg) [![Theory](https://img.shields.io/badge/brainspy-tasks-lightblue.svg)](https://github.com/BraiNEdarwin/brainspy-tasks)

A python package based on PyTorch and NumPy to support the study of Reconfigurable Nonlinear Processing Units (RNPUs) [[1]](https://doi.org/10.1038/s41586-019-1901-0)[[2]](https://arxiv.org/abs/2007.12371)[[4]](https://arxiv.org/abs/2605.13477) as low-power computational units in the context of neural networks. The aim of the package is to support key functions for hardware setups and algorithms related to searching functionality on RNPUs and RNPU architectures both in simulations and in hardware. The package is part of the brains-py project, a set of python libraries to support the development of nano-scale in-materio hardware for designing hardware accelerators for neural-network like operations. This package is based on several peer-reviewed scientific publications.

## 1. About this fork
This is a personal fork of [brains-py](https://github.com/BraiNEdarwin/brains-py), maintained by **Manuel Escudero** ([@manel-esc](https://github.com/manel-esc)). It is based on the official distribution by the Brains team of the NanoElectronics group at the University of Twente. Its aim is to update the packaging and dependencies and to make general improvements.

## 2. Instructions

You can find detailed instructions for the following topics on the [wiki](https://github.com/BraiNEdarwin/brains-py/wiki):

* [Introduction](https://github.com/BraiNEdarwin/brains-py/wiki/A.--Introduction): Provides a general description behind the background of this project project. These instructions are strongly recommended for new students joining the research group.
* [Package description](https://github.com/BraiNEdarwin/brains-py/wiki/C.-Package-Description): Gives more information on how the package is structured and the particular usage of files.
* [Installation instructions](https://github.com/BraiNEdarwin/brains-py/wiki/B.-Installation-Instructions): How to correctly install this package
* [User instructions and usage examples](https://github.com/BraiNEdarwin/brains-py/wiki/E-.-Usage-examples): Instructions for users and examples on how brains-py can be used for different purposes
* [Developer instructions](https://github.com/BraiNEdarwin/brains-py/wiki/D.-Developer-Instructions): Instructions for people wanting to develop brains-py

### Installing this fork
 
```bash
pip install git+https://github.com/your-github/brains-py.git
```
 
The package is still imported as `brainspy`, so existing code written for the official distribution should keep working.

## 3. License and libraries

This code is released under the GNU GENERAL PUBLIC LICENSE Version 3. Click [here](https://github.com/BraiNEdarwin/brains-py/blob/master/LICENSE) to see the full license.
The package relies on the following libraries:

* General support libraries:
  * PyTorch, NumPy, tensorboard, tqdm and matplotlib
* Drivers and hardware setups:
  * nidaqmx, pypiwin32
* Configurations:
  * pyyaml
* Linting, and testing:
  * unittest, mypy, flake8, coverage

## 4. Related scientific publications

[1] Chen, T., van Gelder, J., van de Ven, B., Amitonov, S. V., de Wilde, B., Euler, H. C. R., ... & van der Wiel, W. G. (2020). Classification with a disordered dopant-atom network in silicon. _Nature_, _577_(7790), 341-345. [https://doi.org/10.1038/s41586-019-1901-0](https://doi.org/10.1038/s41586-019-1901-0)
 
[2] Euler, H. C. R., Alegre-Ibarra, U., van de Ven, B., Broersma, H., Bobbert, P. A., & van der Wiel, W. G. (2020). Dopant Network Processing Units: Towards Efficient Neural-network Emulators with High-capacity Nanoelectronic Nodes. [https://arxiv.org/abs/2007.12371](https://arxiv.org/abs/2007.12371)
 
[3] Euler, H. C. R., Boon, M. N., Wildeboer, J. T., van de Ven, B., Chen, T., Broersma, H., Bobbert, P. A., & van der Wiel, W. G. (2020). A Deep-Learning Approach to Realising Functionality in Nanoelectronic Devices. _Nature Nanotechnology_. [https://doi.org/10.1038/s41565-020-00779-y](https://doi.org/10.1038/s41565-020-00779-y)
 
[4] Kareem, J., Cassola, L., Cool, R. J. C., van Slooten, J. I., Hueting, R. J. E., Bobbert, P. A., & van der Wiel, W. G. (2026). Space-Charge-Driven Nonlinear Charge Transport in Silicon Reconfigurable Nonlinear-Processing Units. [https://arxiv.org/abs/2605.13477](https://arxiv.org/abs/2605.13477)

