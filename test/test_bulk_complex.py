import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import BerryPy.TightBinding as tb
import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

####### modeling #######
t1 = -0.3
t2 = 0.5
t3 = 1/5
gamma1 = 5/3
gamma2 = 1/3

dim = 1             # geometrical dimension of the system
site_num = 2        # number of the sites in a unit cell
lattice_vec = [[1]] # lattice vectors

''' 
    intra-cell coupling terms: for each coupling term, the input list is formatted as: 
    [index of the annihilator, index of the creator, coefficient]
'''
intra_cell = [[0, 1, t1 - gamma1/2],
          [1, 0, t1 + gamma1/2]]

'''
    inter-cell coupling terms: for each coupling term, the input list is formatted as:
    [index of the annihilator, index of the creator, coefficient, vector from the cell of annihilator to the cell of creator]
'''
inter_cell = [[1, 0, t2 - gamma2/2, (1,)],
             [0, 1, t2 + gamma2/2, (-1,)],
             [0, 0, t3, (2,)],
             [0, 0, t3, (-2,)]]



model = tb.TightBindingModel(dim=dim,
                                    SiteNum=site_num,
                                    LatticeVec=lattice_vec,
                                    InCell=intra_cell,
                                    InterCell=inter_cell)

for j in range(10):
    k = np.random.randn(2) * 2 * np.pi
    H1 = model.get_bulk_Hamiltonian(k)
    H2 = model.get_bulk_Hamiltonian_old(k)
    print(spla.norm(H2-H1))
