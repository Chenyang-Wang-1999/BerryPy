# BerryPy Manual

## Introduction

BerryPy is a python package for Berry phase, Berry curvature and Chern number calculation. 

## Features

1. Flexibility for user defined eigen solver
2. Support loops in high dimensional parametric space
3. Non-Hermitian Berry phase support

##  Tutorial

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
   <font color = red> (Some problem with non-Hermitian matrices, use BerryLoop)</font>Calculate Berry phase and parallel transport eigen vectors around a certain loop in parametric space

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

 

