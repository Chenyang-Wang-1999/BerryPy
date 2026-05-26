import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from math import sin,cos,sqrt,pi
from cmath import exp
import numpy as np
from BerryPy.TightBinding import TightBindingModel
from scipy.sparse import linalg as spLA
import matplotlib.pyplot as plt

def Haldane_Hamiltonian(t1,t2,phi,M=0,a = 1/sqrt(3)):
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
                 [1,1,t2*exp(1j*phi),(1,0)],
                 [1,1,t2*exp(1j*phi),(-1,1)],
                 [1,1,t2*exp(1j*phi),(0,-1)],
                 [1, 1, t2 * exp(-1j * phi), (-1, 0)],
                 [1, 1, t2 * exp(-1j * phi), (0, 1)],
                 [1, 1, t2 * exp(-1j * phi), (1, -1)],

                 [0, 0, t2 * exp(1j * phi), (-1, 0)],
                 [0, 0, t2 * exp(1j * phi), (0, 1)],
                 [0, 0, t2 * exp(1j * phi), (1, -1)],
                 [0, 0, t2 * exp(-1j * phi), (1, 0)],
                 [0, 0, t2 * exp(-1j * phi), (-1, 1)],
                 [0, 0, t2 * exp(-1j * phi), (0, -1)]
                 ]
    Haldane = TightBindingModel(2,2,Lattice,InCell,InterCell)
    SiteCoord0 = np.array([0,0])
    SiteCoord1 = Haldane.cart2lattice(np.array([0,a/sqrt(3)]))
    Haldane.SiteCoord = [SiteCoord0,SiteCoord1]
    return Haldane

def test_2D_model(model:TightBindingModel):
    # calculate PBC band
    N = 99 + 4
    Gamma = [0, 0]
    M = [1 / 2, 0]
    K = [2 / 3, 1 / 3]
    HighSymPoints = np.array([Gamma, M, K, Gamma])
    kn = np.linspace(0, 3, N)
    HighSymLine = [np.interp(kn, np.array([0, 1, 2, 3]), HighSymPoints[:, i]) for i in range(2)]
    HighSymLine = np.vstack(HighSymLine)
    

    Eigvs = np.zeros((model.SiteNum, N))
    for j in range(N):
        Hk = model.get_bulk_Hamiltonian_dense(HighSymLine[:,j])
        eigv,eigvec = np.linalg.eigh(Hk)
        Eigvs[:,j] = eigv
    plt.plot(kn,Eigvs.transpose(),'b.')

    print('Start assembling ...')

    Nx = 50
    Ny = 50
    points = [(px,py) for px in range(Nx) for py in range(Ny)]
    H = model.generate_OBC_bulk(points)
    print('Finish assembling.')
    # eigvs,eigvec = spLA.eigsh(H,1000,which='SM')
    H_dense = H.todense()
    eigvs,eigvec = np.linalg.eigh(H_dense)


    plt.plot(1.5*np.ones_like(eigvs),eigvs,'r+')
    plt.show()


if __name__ == '__main__':
    H = Haldane_Hamiltonian(1,0.2,pi/2, 1)
    test_2D_model(H)