import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import BerryPy as bp
from math import sin,cos,pi
import scipy.linalg as LA
import matplotlib.pyplot as plt
import numpy as np

def test_savetxt():
    dim = 2
    siteNum = 3
    LatticeVec = [[cos(0),cos(pi/3)],
                  [sin(0),sin(pi/3)]]
    u = 1
    v = 0.5
    w = 1
    InCell = [[0, 1, v],
              [1, 0, v],
              [1, 2, u],
              [2, 1, u]]
    InterCell = [[0, 2, w, (-1,-1)],
                 [2, 0, w, (1,1)],
                 [1, 1, w, (2,0)],
                 [1, 1, w, (-2,0)],
                 [0, 0, w, (2,1)],
                 [0, 0, w, (-2,-1)],
                 [2, 2, w, (0,2)],
                 [2, 2, w, (0,-2)]
                 ]
    tb = bp.TightBinding.TightBindingModel(dim=dim, SiteNum=siteNum, LatticeVec=LatticeVec,
                           InCell=InCell, InterCell=InterCell)
    tb_super = tb.get_supercell(CoordList=[(i,0) for i in range(10)],
                     NewLatticeVec=[[10,0],
                                    [0,1]])
    tb_trun = tb_super.truncate(0)
    H = tb_trun.get_bulk_Hamiltonian_dense((None,))
    eigvs = LA.eigh(H,eigvals_only=True)
    plt.plot(np.sort(eigvs),'-x')
    tb_trun.save_to_file('test.txt')

def test_readline():
    infile= open('test.txt','r')
    line = infile.readline()
    while line:
        print(line)

        line = infile.readline()
    print(line)

def test_loadtxt():
    tb = bp.TightBinding.TightBindingModel()
    tb.load_from_file('test.txt')
    H = tb.get_bulk_Hamiltonian_dense((None,))
    eigvs = LA.eigh(H, eigvals_only=True)
    plt.plot(np.sort(eigvs),'-+')

if __name__ == '__main__':
    test_savetxt()
    test_loadtxt()
    plt.show()