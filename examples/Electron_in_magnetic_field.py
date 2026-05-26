# main part of BerryPy
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from BerryPy import BerrySolver as BS
from BerryPy.MatrixSolver import MatrixSolver

# Modules for data processing, optional
import numpy as np
from math import sin,cos,pi

# Figure plotting, optional
    # 2D plot
import matplotlib.pyplot as plt
import matplotlib.cm as cm
    # 3D plot
from scipy.spatial import Delaunay
try:
    # mayavi can only be installed on x64 version
    from mayavi import mlab
    Has_mayavi = True
except:
    from mpl_toolkits.mplot3d import Axes3D
    Has_mayavi = False
    import matplotlib.tri as mtri


# Calculate Berry curvature and Chern number of Electron in Magnetic field:
# Hamiltonian: H = hx*sigmax + hy*sigmay + hz*sigmaz
# By BerryPy, we will show that:
# - Zak phase of SSH model: hx = v + w*cos(k), hy = v + w*sin(k). When v > w, Zak phase = pi, else, Zak phase = 0
# - Topological Charge at (0,0,0). We will show that by:
# - - 1. calculating Chern number directly
# - - 2. Wilson loop approach

# 1. Define Hamiltonian. The input is the parameters and the output is the matrix
def H_electron_in_B(params):
    sigmax = np.array([[0, 1], [1, 0]])
    sigmay = np.array([[0, -1j], [1j, 0]])
    sigmaz = np.array([[1, 0], [0, -1]])
    return params[0] * sigmax + params[1] * sigmay + params[2] * sigmaz


# define solvers
# define matrix solver
ms = MatrixSolver(Hamiltonian=H_electron_in_B,
                  speed=True,  # fast solver (speed >> io)
                  dim=3,  # 3D parametric space (hx,hy,hz)
                  hermitian=True)  # Hermitian Hamiltonian
# define berry solver
bs = BS.BerrySolver(EigenSolver=ms,
                    modelname="Electron_in_Magnetic")

# 2. SSH model
def SSHZakPhase(bs:BS.BerrySolver):

    # define path
    N = 50
    k = np.linspace(-pi,pi,N)
    # trivial: v > w
    v = 1
    w = 0.5

    hx = v + w*np.cos(k)
    hy = v + w*np.sin(k)
    hz = np.zeros_like(k)
    params = np.vstack([hx,hy,hz])

    # Calculate Zak phase
    Zak = bs.BerryLoop(params,
                 bands=[0])
    print("v = %.2f, w = %.2f, Zak phase = %.10f pi"%(v,w,Zak/pi))

    # non - trivial: v < w
    v = 1
    w = 1.5

    hx = v + w * np.cos(k)
    hy = v + w * np.sin(k)
    hz = np.zeros_like(k)
    params = np.vstack([hx, hy, hz])

    # Calculate Zak phase
    Zak = bs.BerryLoop(params,
                       bands=[0])
    print("v = %.2f, w = %.2f, Zak phase = %.10f pi" % (v, w, Zak / pi))

# 3. Topological charge
def TopoCharge_BerryCurvature(bs:BS.BerrySolver):
    # define meshgrid
    M = 49
    N = 51
    theta = np.linspace(0,pi,M)
    phi = np.linspace(-pi,pi,N)
    Phi,Theta = np.meshgrid(phi,theta)

    MeshGrid = np.zeros((3,M,N))
    MeshGrid[0,:,:] = 2*np.sin(Theta)*np.cos(Phi)
    MeshGrid[1,:,:] = np.sin(Theta)*np.sin(Phi)
    MeshGrid[2,:,:] = 4*np.cos(Theta)

    # Calculate Berry flux
    BerryFlux,Area = bs.Curvature(MeshGrid,1)
    bs.SaveCsv(BerryFlux,"BerryFlux.csv")

    # Calculate Chern number
    Chern = BerryFlux.sum()/(2*pi)
    print("Chern number: %.10f"%(Chern))

    # Draw Berry curvature
    NonDegenratePoints = (Area > 1e-12)
    Theta_grid = (Theta[:-1,:-1]+
                  Theta[:-1,1:]+
                  Theta[1:,1:]+
                  Theta[1:,:-1])/4
    Phi_grid = (Phi[:-1,:-1]+
                Phi[:-1,1:]+
                Phi[1:,1:]+
                Phi[1:,:-1])/4
    Theta_nondegenrate = Theta_grid[NonDegenratePoints]
    Phi_nondegenrate = Phi_grid[NonDegenratePoints]
    Tri = Delaunay(np.vstack([Theta_nondegenrate,Phi_nondegenrate]).transpose())
    x_nondegenerate = 2*np.sin(Theta_nondegenrate) * np.cos(Phi_nondegenrate)
    y_nondegenerate = np.sin(Theta_nondegenrate) * np.sin(Phi_nondegenrate)
    z_nondegenerate = 4*np.cos(Theta_nondegenrate)
    C = BerryFlux[NonDegenratePoints]/Area[NonDegenratePoints]
    if(Has_mayavi):
        bcurl = mlab.triangular_mesh(x_nondegenerate,
                             y_nondegenerate,
                             z_nondegenerate,
                             Tri.simplices,
                             scalars = C)
        mlab.colorbar(bcurl)
        mlab.show()
    else:
        my_map = cm.ScalarMappable(cmap=cm.rainbow)
        my_map.set_clim(vmin=C.min(), vmax=C.max())
        my_map.set_array(C)
        fig = plt.figure(1)
        ax = Axes3D(fig)
        all_triangles = Tri.simplices
        P = ax.plot_trisurf(x_nondegenerate,
                        y_nondegenerate,
                        z_nondegenerate,
                        triangles= all_triangles,
                        shade='interp')
        # P.set_facecolor()
        FaceColorData = [(C[t[0]]+C[t[1]]+C[t[2]])/3 for t in all_triangles]
        FaceColors = my_map.to_rgba(FaceColorData)
        P.set_facecolor(FaceColors)
        plt.colorbar(my_map)
        ax.auto_scale_xyz([-3,3],[-3,3],[-3,3])
        plt.show()

# 4. Topological charge, Wilson loop approach
def TopoCharge_Wilson(bs:BS.BerrySolver):
    Nx = 49
    Ny = 51
    theta = np.linspace(0,pi,Nx)
    phi = np.linspace(-pi,pi,Ny)
    Zak = np.zeros_like(theta)
    # Calculate zak phase
    for j,t in enumerate(theta):
        x = sin(t)*np.cos(phi)
        y = sin(t)*np.sin(phi)
        z = cos(t)*np.ones_like(phi)
        Zak[j] = bs.BerryLoop(np.vstack([x,y,z]),[0])
    # Plot zak phases
    fig = plt.figure(1)
    ax = fig.gca()
    ax.set_xlim([0,1])
    ax.set_ylim([-1,1])
    ax.plot(theta/pi,Zak/pi)
    ax.set_xlabel(r"$\theta (\pi)$")
    ax.set_ylabel(r"Zak phase $(\pi)$")
    ax.set_title(r"band 0")
    plt.show()

if __name__ == '__main__':
    print("1. SSH model")
    SSHZakPhase(bs)
    print("2. Berry curvature around topological charge")
    TopoCharge_BerryCurvature(bs)
    print("3. Wilson loop approach.")
    TopoCharge_Wilson(bs)