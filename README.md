# BerryPy

A Python package for Berry phase, Berry curvature, and Chern number calculations in Hermitian and non-Hermitian systems.

## Features

- Berry phase and Chern number for arbitrary Hamiltonian models
- Support for high-dimensional parametric spaces
- Non-Hermitian Berry phase with parallel transport via SVD
- Tight-binding model construction (supercell, GBZ, OBC)
- Photonic crystal band structure via MPB integration

## Project Structure

```
berrypy/
├── src/
│   ├── BerryPy/          # Core library
│   ├── TikzPy.py         # TikZ lattice visualization utility
│   ├── meepinstall.sh    # MEEP/MPB installation script
│   └── meepgen.sh        # MEEP rebuild script
├── doc/                  # Documentation
├── examples/             # Example scripts
├── test/                 # Test scripts
└── setup.py
```

## Installation

```bash
python setup.py
```

See [BerryPy Manual](doc/BerryPy%20Manual.md) for detailed documentation, tutorial, and API reference.

## Quick Start

```python
import numpy as np
from BerryPy import BerrySolver, MatrixSolver

# Define a 2-level Hamiltonian (spin-1/2 in magnetic field)
def H(params):
    hx, hy, hz = params
    return np.array([[hz, hx - 1j*hy],
                     [hx + 1j*hy, -hz]])

ms = MatrixSolver(H, speed=True, dim=3, hermitian=True)
bs = BerrySolver(ms, modelname='SpinHalf')

# Compute Berry curvature on a sphere
N = 20
theta, phi = np.meshgrid(np.linspace(0, np.pi, N),
                         np.linspace(0, 2*np.pi, N))
MeshGrids = np.array([np.sin(theta)*np.cos(phi),
                      np.sin(theta)*np.sin(phi),
                      np.cos(theta)])
BerryFlux, Area = bs.Curvature(MeshGrids, band=[0])
print(f"Chern number = {BerryFlux / (2*np.pi):.6f}")
```

More examples in [examples/](examples/).

## Dependencies

- numpy, scipy
- **Optional**: sympy (characteristic polynomial, GBZ), phcpy (GBZ solving), meep+mpb (photonic crystals)

## ChangeLog

### v3.x

- Add mpb module for photonic crystals
- Add GBZ (generalized Brillouin zone)

### v2.x

- Add tight-binding module

### v1.0

- Optimized data saving system
- Fix some bugs

### v0.2

- Multiband Berry phase and Chern number support
- Phase normalization of MatrixSolver module
- Eigenmode sorting: sorted by real part of eigenvalue

### v0.1

- Single band Berry phase calculation and Chern number calculation
- Matrix Hamiltonian wrapper
