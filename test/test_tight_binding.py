import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from BerryPy import TightBinding as TB
import numpy as np
from math import pi,sin,cos,sqrt
from cmath import exp


def Haldane_Hamiltonian(t1,t2,phi,M=0,a = 1):
    # White 0, black 1
    # Lattice vectors
    a1 = [a,0]
    a2 = [a*cos(pi/3),a*sin(pi/3)]
    Lattice = np.array([a1,a2]).transpose()
    # Nearest
    InCell = [[0,0,M],
              [1,1,-M],
              [0,1,t1],
              [1,0,t1]]
    InterCell = [[0,1,t1,(1,-1)],
                 [0,1,t1,(0,-1)],
                 [1,0,t1,(0,1)],
                 [1,0,t1,(-1,1)],
                 # [1,1,t2*exp(1j*phi),(1,0)],
                 # [1,1,t2*exp(1j*phi),(-1,1)],
                 # [1,1,t2*exp(1j*phi),(0,-1)],
                 # [1, 1, t2 * exp(-1j * phi), (-1, 0)],
                 # [1, 1, t2 * exp(-1j * phi), (0, 1)],
                 # [1, 1, t2 * exp(-1j * phi), (1, -1)],

                 [0, 0, t2 * exp(1j * phi), (-1, 0)],
                 [0, 0, t2 * exp(1j * phi), (0, 1)],
                 [0, 0, t2 * exp(1j * phi), (1, -1)],
                 [0, 0, t2 * exp(-1j * phi), (1, 0)],
                 [0, 0, t2 * exp(-1j * phi), (-1, 1)],
                 [0, 0, t2 * exp(-1j * phi), (0, -1)]
                 ]
    Haldane = TB.TightBindingModel(2,2,Lattice,InCell,InterCell)
    SiteCoord0 = np.array([0,0])
    SiteCoord1 = Haldane.cart2lattice(np.array([0,a/sqrt(3)]))
    Haldane.SiteCoord = [SiteCoord0,SiteCoord1]
    return Haldane

if __name__ == '__main__':
    H = Haldane_Hamiltonian(1,1,0,0)
    X = range(40)
    CoordList = [(x,0) for x in X]
    NewLatticeVec = np.array([[40,0],
                              [0,1]]).transpose()
    H_super = H.get_supercell(CoordList,NewLatticeVec)
    fig = H_super.plot_lattice(Data=np.linspace(0,1,H_super.SiteNum))