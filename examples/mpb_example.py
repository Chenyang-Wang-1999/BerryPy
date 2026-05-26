import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import matplotlib.pyplot as plt
import BerryPy as bp
from BerryPy import MPBSolver
import meep as mp
from meep.mpb import ModeSolver

def Hamiltonian(params):
    resolution = 64
    k_points = [mp.Vector3(params[0],params[1])]
    lat = mp.Lattice(mp.Vector3(1,1))
    geom = [mp.Cylinder(radius=0.13,material=mp.Medium(
        epsilon=13#,mu_offdiag=mp.Vector3(0.4j,0,0)
    ))]
    return ModeSolver(
        resolution=resolution,
        num_bands=4,
        k_points=k_points,
        geometry=geom,
        geometry_lattice=lat,
        force_mu=True # must force mu, otherwise gets error
    )

# mpbsolver = MPBSolver.MPBSolver(Hamiltonian,False,2,MPBSolver.PolarMode.TM,
#                                 mu_diag=False,mu_isotropic=False)
# berrysolver = bp.BerrySolver(mpbsolver,'test2021-05-04_15-51',no_time=True)
mpbsolver = MPBSolver.MPBSolver(Hamiltonian,False,2,MPBSolver.PolarMode.TM)
berrysolver = bp.BerrySolver(mpbsolver,'test')
k1 = np.linspace(-0.5,0.5,10)
k2 = np.linspace(-0.5,0.5,10)
K2,K1 = np.meshgrid(k2,k1)
K3 = np.zeros_like(K1)
ParamGrid = np.zeros((2,10,10))
ParamGrid[0,:,:] = K1
ParamGrid[1,:,:] = K2

berrysolver.EigenSolver.batch_run([0,0],8,K1.flatten(),K2.flatten(),K3.flatten(),0,1)
Berry = berrysolver.Curvature(ParamGrid,1)
print('band 1:',Berry[0].sum()/(2*np.pi))
Berry = berrysolver.Curvature(ParamGrid,2)
print('band 2:',Berry[0].sum()/(2*np.pi))
Berry = berrysolver.Curvature(ParamGrid,3)
print('band 3:',Berry[0].sum()/(2*np.pi))
Berry = berrysolver.Curvature(ParamGrid,4)
print('band 4:',Berry[0].sum()/(2*np.pi))

