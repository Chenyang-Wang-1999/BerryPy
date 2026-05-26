# BerryPy Manual

## Introduction

BerryPy is a python package for Berry phase, Berry curvature and Chern number calculation. 

## Features

1. Flexibility for user defined eigen solver
2. Support loops in high dimensional parametric space
3. Non-Hermitian Berry phase support
4. Tight-binding model construction with supercell, GBZ, and OBC support
5. Photonic crystal band structure via MPB integration

## Installation

### Prerequisites

- Python >= 3.6
- numpy
- scipy
- **Optional**: sympy (for characteristic polynomial and GBZ calculations)
- **Optional**: phcpy (for polynomial homotopy continuation in GBZ solving)
- **Optional**: meep + mpb (for photonic crystal eigenmode calculations)

### Install from source

```bash
cd berrypy
python setup.py
```

This will:
1. Detect available optional dependencies (sympy, phcpy, meep) and write feature flags to `src/BerryPy/flags.py`
2. Copy the `BerryPy` package to your user site-packages directory


### Verify installation

```python
import BerryPy
print(BerryPy.version)
```

## Tutorial

### SSH Model: Zak Phase Calculation

The Su-Schrieffer-Heeger (SSH) model is a 1D tight-binding model with two sites per unit cell and alternating hopping amplitudes `u` and `v`. The Zak phase (1D Berry phase) distinguishes the topologically trivial (`u > v`) and nontrivial (`u < v`) phases.

**Step 1: Define the Hamiltonian**

```python
import numpy as np
from math import sin, cos

def SSH_Hamiltonian(params):
    k = params[0]
    u, v = 1.0, 0.5  # hopping amplitudes (v < u: trivial phase)
    H = np.array([[0, u + v * exp(-1j * k)],
                  [u + v * exp(1j * k), 0]], dtype=complex)
    return H
```

**Step 2: Create MatrixSolver and BerrySolver**

```python
from BerryPy import BerrySolver, MatrixSolver

ms = MatrixSolver(SSH_Hamiltonian, speed=True, dim=1, hermitian=True)
bs = BerrySolver(ms, modelname='SSH')
```

**Step 3: Compute the Zak phase**

Define a closed loop through the 1D Brillouin zone:

```python
N = 50
path = np.linspace(-0.5, 0.5, N, endpoint=False).reshape(1, -1)

# Compute Berry phase for the lower band (band 0)
berry_phase = bs.BerryLoop(path, bands=[0])
print(f"Zak phase = {berry_phase}")
```

**Step 4: Chern number in 2D**

For a 2D system (e.g., Haldane model), the Chern number is computed via Berry curvature integration:

```python
N_grid = 20
k2, k1 = np.meshgrid(np.linspace(-0.5, 0.5, N_grid),
                     np.linspace(-0.5, 0.5, N_grid))
ParamsGrid = np.zeros((2, N_grid, N_grid))
ParamsGrid[0, :, :] = k1
ParamsGrid[1, :, :] = k2

BerryFlux, Area = bs.Curvature(ParamsGrid, band=[0])
chern = BerryFlux / (2 * np.pi)
print(f"Chern number = {chern}")
```

See `examples/Electron_in_magnetic_field.py` and `examples/HaldaneBulk.py` for complete working examples.

## User Interface

### Berry Solver class (in BerrySolver.py)

```python
class BerrySolver:
    EigenSolver
    name: str
    dim: int
    speed: bool
    modelpath: str
    def EigenVecName(params,band) -> str: filename
    def InnerProd(self,params1,band1,params2,band2) -> float: InnerProduct
    def loop(self,path:np.ndarray,bands:np.ndarray,RiemannSurface = None,saveloop = True) -> float: BerryPhase
    def Curvature(self,MeshGrids:np.ndarray,band) -> tuple: (BerryFlux, Area)
```

1. `EigenSolver` : a wrapper for user defined eigen solvers. It must have following members:

   ```python
   class EigneSolver:
       dim: int # Dimension of parametric space
       speed: bool # Speed of eigensolver. True for fast and False for slow
       def filename(params,band) -> str: filename  # To save files
       def run(params,bands,save:bool) -> tuple: (LEigVs,REigVs,EigVals)
   ```

   - `dim`: dimension of parametric space

   - `run(params,bands= None,save=False)`: run solver to get eigenvalues and eigenvectors

     ```python
     LEigVs,REigVs,EigVals = EigenSolver.run(params,bands= None,save=False)
     ```

     - `LEigVs`: Column vectors of left eigenvectors. $H^\dagger u_l=E^* u_l$
     - `REigVs`: Column vectors of right eigenvectors
     - `save` parameter: save eigenvalues and eigenvectors as
       `filename`+
       - `'LEigV.csv'` for left eigenvectors
       - `'REigV.csv'` for right eigenvectors
       - `'EigVal.csv'` for eigenvalues
     - `bands`: bands to solve. The lowest band is labeled by `0` `None` for all bands.

   - `speed`: the speed of eigen solver compared to file IO
     `0`for low speed, `1`for high speed

   - `filename`: filename for low speed solver, which is a function of parameters and bands. Return value is the file name

2. `EigenVecName`
   Name the eigenvectors of certain parameters, same as `EigenSolver.filename`

3. `InnerProd(self,params1,band1,params2,band2) -> Innerprod`
   Calculate the inner product of two states with (params1, band1) and (params2, band2). Inner product is defined as: 
   $$
   \langle u(k_1,n_1)\vert u(k_2,n_2)\rangle:=U_L(k_1,n_1)^{\dagger}U_R(k_2,n_2)
   $$
   Where $k_i,n_i,i=1,2$ are the parameter vectors and band No. for the two states, $U_L,U_R$ denotes the left and right eigenvectors, which are defined as:
   $$
   \begin{align}H^{\dagger}U_{L}&=E^*U_{L}\\HU_{R}&=EU_{R}\end{align}
   $$

4. `BerryLoop(self,path:np.ndarray,bands:np.ndarray,RiemannSurface = None,saveloop:bool = False):`
   
   Calculate Berry phase around the loop. 
   
   - `path`: loop path in the parametric space. e.g.
   
   $$
   \begin{matrix}
     x_0 &x_1 &x_2 & \cdots &x_0\\
   y_0 &y_1 &y_2 & \cdots &y_0\\
     z_0 &z_1 &z_2 & \cdots &z_0\\
   \end{matrix}
   $$
   
   - `bands`: The band number for Berry phase calculation
   
     - Single band: Calculate single band Berry phase. 
     - Multi-band: Calculate the sum of Berry phase of all the bands specified by `bands`.
     
   - `RiemannSurface`: bands for Riemann surface
   
   - `saveloop`: return only total Berry phase or Berry phase at each point around the loop.
   
     ```python
     if (saveloop):
         return -np.imag(np.log(np.cumprod(ExpPhase)))
     else:
         return -np.imag(np.log(np.prod(ExpPhase)))
     ```
   
     
   
5. `loop(self,path:np.ndarray,bands:np.ndarray,RiemannSurface = None,saveloop = True)`
**Warning:** Some problems with non-Hermitian matrices, use `BerryLoop` instead. Calculate Berry phase and parallel transport eigen vectors around a certain loop in parametric space.

   - `path`: loop path in the parametric space. 
   $$
   \begin{matrix}
     x_0 &x_1 &x_2 & \cdots &x_0\\
   y_0 &y_1 &y_2 & \cdots &y_0\\
     z_0 &z_1 &z_2 & \cdots &z_0\\
   \end{matrix}
   $$

   - `bands`: The band number for Berry phase calculation

     - Single band: Calculate single band Berry phase. 
     - Multi-band: Calculate Non-Abelian phase for multiband structures.

   - `RiemannSurface`: For loops around non-Hermitian EPs. Set all possible bands for   

   - Mathematics:

     1. Mathematical principle: SVD method\
        (Science, 2020, 370(6520): 1077)\

        1. SVD: $M =W \Sigma V^\dagger$

        2. Parallel transport
           $$\Phi_{\delta}^{L}=\begin{pmatrix}\langle\phi_{1}^{L}\vert\\
           \langle\phi_{2}^{L}\vert\\
           \langle\phi_{3}^{L}\vert
           \end{pmatrix},\Phi_{\delta}^{R}=\begin{pmatrix}\vert\phi_{1}^{R}\rangle & \vert\phi_{2}^{R}\rangle & \vert\phi_{3}^{R}\rangle\end{pmatrix}$$

           $$M^{(\delta_{m},\delta_{m+1})}=\Phi_{\delta_{m}}^{L}\Phi_{\delta_{m+1}}^{R}=W\Sigma V^{\dagger}=W\Sigma W^{\dagger}(VW^{\dagger})^{\dagger}=QU^{\dagger}$$
           $$\tilde{\Phi}_{\delta_{m+1}}^{R}=\Phi_{\delta_{m+1}}^{R}U$$

     2. Parallel Gauge: 

        1. Slow solver: make a new directory'./Parallel/', and save the parallel eigenvalues in the directory 
        2. Fast solver: save in one file './Parallel.csv'

     3. Berry Phase: 

        1. After a parallel transport, the phase compared to the initial state is the Berry phase
        2. Non-Hermitian: if the inner product is less than a threshold, a new loop is continued.

6. `Curvature(self,MeshGrids:np.ndarray,band) -> (BerryFlux,Area)`
   Calculate the Berry curvature on a 2D mesh grid. 

   Inputs:

   - `MeshGrids`: $(d,N_x,N_y)$ dimensional array. Where $d$ is the dimension of parametric space, $N_x,N_y$ are the numbers of points in $X,Y$ directions. e. g., for parametric surface in three dimensional parametric space:
     $$
     \begin{cases}
     x=x(u,v)\\
     y=y(u,v) & u,v\in[0,1]\\
     z=z(u,v)
     \end{cases}
     $$
     In this case: 
     $$
     \begin{align*}
     \text{MeshGrids[0,:,:]}&=\left[\begin{matrix}
     x(u_0,v_0) & x(u_0,v_1) & \dots &x(u_0,v_{N_y-1}) \\
     x(u_1,v_0) & x(u_1,v_1) & \dots &x(u_1,v_{N_y-1}) \\
     \vdots & \vdots & \ddots & \vdots \\
     x(u_{N_x-1},v_0) & x(u_{N_x-1},v_1) & \dots & x(u_{N_x-1},v_{N_y-1})
     \end{matrix}\right]\\
     \text{MeshGrids[1,:,:]}&=\left[\begin{matrix}
     y(u_0,v_0) & y(u_0,v_1) & \dots &y(u_0,v_{N_y-1}) \\
     y(u_1,v_0) & y(u_1,v_1) & \dots &y(u_1,v_{N_y-1}) \\
     \vdots & \vdots & \ddots & \vdots \\
     y(u_{N_x-1},v_0) & y(u_{N_x-1},v_1) & \dots & y(u_{N_x-1},v_{N_y-1})
     \end{matrix}\right]\\
     \text{MeshGrids[2,:,:]}&=\left[\begin{matrix}
     z(u_0,v_0) & z(u_0,v_1) & \dots &z(u_0,v_{N_y-1}) \\
     z(u_1,v_0) & z(u_1,v_1) & \dots &z(u_1,v_{N_y-1}) \\
     \vdots & \vdots & \ddots & \vdots \\
     z(u_{N_x-1},v_0) & z(u_{N_x-1},v_1) & \dots & z(u_{N_x-1},v_{N_y-1})
     \end{matrix}\right]
     \end{align*}
     $$

   - `band`: bands to solve.

     - Single band: calculate Berry curvature of a single band.
     - Multi bands: calculate  the sum of Berry curvature of multi bands

### MPB module

```python
class MPBSolver:
    # Hamiltonian: function from parametric space to Hamiltonian
    speed: bool  # Solver speed. For large matrix, speed = fast
    dim: int  # Dimension of parametric space
    mode: PolarMode
    epsilon_isotropic: bool # whether epsilon is isotropic
    mu_isotropic: bool # whether mu is isotropic
    epsilon_diag: bool # whether epsilon is diagonal
    mu_diag: bool # whether mu is diagonal
    ms: ModeSolver
    save_func = lambda fname,X:np.savetxt(fname,X,delimiter=',')
    sqrepsilonxx: np.ndarray
    sqrepsilonyy: np.ndarray
    sqrepsilonzz: np.ndarray
    sqrepsilonxy: np.ndarray
    sqrepsilonxz: np.ndarray
    sqrepsilonyz: np.ndarray
    sqrmuxx: np.ndarray
    sqrmuyy: np.ndarray
    sqrmuzz: np.ndarray
    sqrmuxy: np.ndarray
    sqrmuxz: np.ndarray
    sqrmuyz: np.ndarray
    def __init__(self, Hamiltonian, speed, dim, mode:PolarMode,
                 epsilon_isotropic:bool = True,
                 epsilon_diag:bool = True,
                 mu_isotropic:bool = True,
                 mu_diag:bool = True)
    
    def filename(self, params, band) -> str: filename
        
    def run(self,params,bands,save:bool = True)
    
    def batch_run(self,params, max_band, kx,ky,kz,
                  kxind:int = 0,
                  kyind:int = -1,
                  kzind:int = -1)
    
    def get_sqrt_constutitional(self)
    
    
```

MPBSolver class is a wrapper for MIT Photonic Band(MPB) to calculate eigenmodes of photonic crystals. 

### Matrix solver module

```python
class MatrixSolver:
    Hamiltonian #function from parametric space to Hamiltonian 
    speed: bool             # Solver speed. For large matrix, speed = fast
    dim: int                # Dimension of parametric space
    def filename(self,params,band):
        return ''
    hermitian: bool
    tridiagonal: bool
    def run(self,params,bands= None,save:bool=False) -> (LEigV,REigV,EigVals)
    
```

MatrixSolver is the simplest eigensolver wrapper. Given a Hamiltonian function `H(params)` that returns a matrix, it diagonalizes the matrix using `scipy.linalg.eigh` (for Hermitian) or `scipy.linalg.eig` (for non-Hermitian), and returns normalized left/right eigenvectors and eigenvalues.

## TightBinding module (TightBinding.py)

The `TightBindingModel` class provides a high-level interface for constructing tight-binding Hamiltonians. It supports arbitrary spatial dimension, multi-orbital unit cells, and both Hermitian and non-Hermitian hoppings.

```python
class TightBindingModel:
    dim: int                   # Spatial dimension
    SiteNum: int               # Number of sites per unit cell
    LatticeVec: np.ndarray     # Lattice vectors (dim x dim, column-major)
    ReciproticalVec: np.ndarray # Reciprocal lattice vectors
    InCell: list               # Intra-cell couplings [from, to, strength]
    InterCell: list            # Inter-cell couplings [from, to, strength, cell_index]
    SiteCoord: list            # Fractional coordinates of each site
    FarthestCoupling: list     # Farthest inter-cell hopping distance per dimension

    def __init__(self, dim=1, SiteNum=1, LatticeVec=None,
                 InCell=None, InterCell=None, SiteCoord=None)

    # Hamiltonian construction
    def get_bulk_Hamiltonian(k) -> scipy.sparse.coo_matrix
    def get_bulk_Hamiltonian_dense(k) -> np.ndarray
    def get_bulk_Hamiltonian_complex(beta) -> scipy.sparse.coo_matrix
    def get_bulk_Hamiltonian_diff(beta, orders) -> list

    # Symbolic methods (require sympy)
    def get_continuum_Hamiltonian() -> sympy.Matrix
    def get_characteristic_polynomial(N_process=1) -> sympy.Poly
    def get_characteristic_polynomial_data() -> (coeffs, monomial_degrees)

    # Generalized Brillouin Zone (requires sympy + phcpy)
    def get_GBZ(N_phi, N_process=1) -> (flag, E, beta)

    # Supercell and boundary conditions
    def get_supercell(CoordList, NewLatticeVec) -> TightBindingModel
    def get_supercell_and_eliminate(CoordList, NewLatticeVec, eliminate) -> TightBindingModel
    def generate_OBC_bulk(Coords) -> scipy.sparse.coo_matrix

    # Model manipulation
    def truncate(truncate_dim) -> TightBindingModel
    def join(another, direction, inter_hopping) -> TightBindingModel
    def locally_transform(V, tol=1e-10) -> TightBindingModel
    def get_exponentially_scaled_system(r) -> TightBindingModel
    def add_coupling_term(term)

    # Serialization
    def save_to_file(filename)
    def load_from_file(filename)

    # Utilities
    def cart2lattice(cart) -> np.ndarray
    def lattice2cart(lattice) -> np.ndarray
    def reciprocal2cart(recip) -> np.ndarray
    def cart2reciprocal(cart) -> np.ndarray
    def print_all_coordinates(filename)
    def plot_lattice(...)
```

### Key Methods

- **`get_bulk_Hamiltonian(k)`**: Returns the Bloch Hamiltonian `H(k)` as a sparse matrix for real momentum `k`. The phase factor for inter-cell coupling from site `i` to site `j` across cell `R` is `exp(2πi k·R)`.

- **`get_bulk_Hamiltonian_complex(beta)`**: Same as above but uses complex factors `beta_j = exp(2πi k_j)` directly. Useful for non-Hermitian systems where `k` may be complex (generalized Brillouin zone).

- **`get_GBZ(N_phi, N_process)`**: Computes the generalized Brillouin zone for non-Hermitian systems. Solves the characteristic polynomial `det(H(beta) - E) = 0` together with `∂det/∂beta = 0` using PHCpack homotopy continuation. Returns `(success_flag, E_array, beta_array)`.

- **`get_supercell(CoordList, NewLatticeVec)`**: Creates a supercell by tiling the unit cell at the specified lattice coordinates. The new lattice vectors define the supercell periodicity.

- **`join(another, direction, inter_hopping)`**: Joins two models along a specified direction with inter-model hopping, useful for constructing heterostructures.

- **`truncate(truncate_dim)`**: Removes one spatial dimension by cutting inter-cell couplings along that direction, creating a quasi-1D or quasi-2D system.

- **`save_to_file` / `load_from_file`**: Serialize the model definition (lattice vectors, couplings, site coordinates) to a human-readable text file.

### Example: SSH Model with TightBindingModel

```python
from BerryPy import TightBinding
import numpy as np

dim = 1
SiteNum = 2
LatticeVec = np.array([[1.0]])
SiteCoord = np.array([[0.0], [0.5]])
InCell = [[0, 1, 1.0],    # u: intra-cell hopping
          [1, 0, 1.0]]
InterCell = [[1, 0, 0.5, (1,)]]  # v: inter-cell hopping to next cell

ssh = TightBinding.TightBindingModel(
    dim=dim, SiteNum=SiteNum,
    LatticeVec=LatticeVec,
    InCell=InCell, InterCell=InterCell,
    SiteCoord=SiteCoord
)

# Get Bloch Hamiltonian at k = 0.25
k = np.array([0.25])
H = ssh.get_bulk_Hamiltonian(k).toarray()
```

## TightBindingSym module (TightBindingSym.py)

A symbolic variant of `TightBindingModel` using sympy matrices. All quantities (lattice vectors, coordinates, Hamiltonian) are represented symbolically for exact analytical manipulation.

```python
class TightBoundingModelSym:
    dim: int
    SiteNum: int
    LatticeVec: sp.Matrix
    InCell: list
    InterCell: list
    SiteCoord: list

    def __init__(self, dim, SiteNum, LatticeVec,
                 InCell=[], InterCell=[], SiteCoord=None)

    def get_bulk_Hamiltonian() -> sp.SparseMatrix
    def cart2lattice(cart) -> sp.Matrix
    def lattice2cart(lattice) -> sp.Matrix
    def reciprocal2cart(recip) -> sp.Matrix
    def cart2reciprocal(cart) -> sp.Matrix
```

Use `TightBindingModel.get_continuum_Hamiltonian()` for symbolic Hamiltonians in the numerical class — `TightBoundingModelSym` is a standalone alternative for purely symbolic workflows.

## Characteristic Polynomial (charpoly_berkowitz.py)

Computes the characteristic polynomial of a symbolic matrix using the Berkowitz algorithm (division-free, works over polynomial rings).

```python
def charpoly_berkowitz(M, gen, other_vars, N_process=1) -> sp.Poly
```

- `M`: sympy matrix
- `gen`: polynomial variable (typically energy `E`)
- `other_vars`: additional symbolic variables (e.g., beta coefficients)
- Returns: a sympy `Poly` object in the polynomial ring `CC[gen, *other_vars]`

Used internally by `TightBindingModel.get_characteristic_polynomial()`.

## Configuration (flags.py)

The `flags.py` file is auto-generated by `setup.py` at install time. It defines:

| Flag | Description |
|------|-------------|
| `HAVE_SYMPY` | Whether sympy is available |
| `HAVE_PHCPY` | Whether phcpy is available |
| `HAVE_MEEP` | Whether meep/mpb is available |
| `version` | Package version string |
| `exec_path` | Python executable directory |
| `site_packages` | User site-packages path |

## Examples

Working examples are in the `examples/` directory:

| File | Description |
|------|-------------|
| `Electron_in_magnetic_field.py` | Berry phase, Zak phase, and Chern number for spin-1/2 in magnetic field |
| `HaldaneBulk.py` | Haldane model: bulk bands, Berry curvature, Chern number sweeps, GBZ |
| `example_gbz.py` | Non-Hermitian 1D chain: GBZ calculation and OBC spectrum comparison |
| `DrawHaldaneModel.py` | Haldane model supercell construction and TikZ lattice visualization |
| `mpb_example.py` | Photonic crystal Berry phase using MPB solver |

Run any example with:

```bash
python examples/Electron_in_magnetic_field.py
```

## Tests

Test files are in the `test/` directory. They validate specific features:

| File | Tests |
|------|-------|
| `test.py` | Basic Berry phase and Zak phase |
| `test_save_and_load.py` | Model serialization roundtrip |
| `test_join.py` | Model joining (heterostructure) |
| `test_GBZ_from_file.py` | GBZ from saved models |
| `test_bulk_matrix_derivative.py` | Hamiltonian derivatives |
| `test_char_poly_generation.py` | Characteristic polynomial computation |
| `test_exponential_scaling.py` | Exponential scaling transform |
| `test_OBC_bulk_generation.py` | Open boundary condition construction |
| `test_quasi_1D_GBZ.py` | Quasi-1D GBZ from 2D models |
| `test_bulk_complex.py` | Complex band structure |
| `test_tight_binding.py` | TightBinding model construction |
