import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import matplotlib.pyplot as plt
from BerryPy import TightBinding
from mpl_toolkits.mplot3d import Axes3D
from scipy import linalg as LA

'''
    This is an example of calculating generalized Brillouin zone (GBZ) for a non-Hermitian system. 
    The Hamiltonian is in example_gbz.md
'''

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



tb = TightBinding.TightBindingModel(dim=dim,
                                    SiteNum=site_num,
                                    LatticeVec=lattice_vec,
                                    InCell=intra_cell,
                                    InterCell=inter_cell)


####### calculation of GBZ #######
calculation_flag, E, beta = tb.get_GBZ(N_phi = 50)

####### visualization #######
# draw GBZ
plt.figure(1)
plt.title("GBZ")
plt.plot(beta.real, beta.imag, '.')
plt.xlabel("real(beta)")
plt.ylabel("imag(beta)")

# draw real part of eigen-energy on GBZ
fig = plt.figure(2)
ax = fig.add_subplot(projection='3d')
ax.plot(beta.real, beta.imag, E.real,'b.')
ax.plot(beta.real, beta.imag, E.imag, 'r.')
ax.set_xlabel("real(beta)")
ax.set_ylabel("imag(beta)")
ax.set_zlabel("real/imag(E)")
ax.legend(["real", "imag"])
ax.set_title("Eigen-energy")

# Direct diagonalization of the OBC
N_super = 100
tb_super = tb.get_supercell([(i,) for i in range(N_super)],[[N_super]])
H_super = tb_super.get_bulk_Hamiltonian_dense((None,))
eigs = LA.eig(H_super)
E_super = eigs[0]
plt.figure(3)
plt.plot(E_super.real,E_super.imag,'r.')
plt.plot(E.real,E.imag,'b.')
plt.legend(["OBC", "GBZ"])
plt.xlabel("real(E)")
plt.ylabel("imag(E)")
plt.title("Comparison between OBC and GBZ")

plt.show()