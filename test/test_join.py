import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from BerryPy import TightBinding
import matplotlib.pyplot as plt
from scipy import linalg as LA
import numpy as np

def ssh_model(v:float, w:float, m:float) -> TightBinding.TightBindingModel:
    dim = 1
    SiteNum = 2

    InCell = [
        [0, 0, m],
        [1, 1, -m],
        [0, 1, v], 
        [1, 0, v]]

    InterCell = [
        [0, 1, w, (-1,)],
        [1, 0, w, (1,)]]

    return TightBinding.TightBindingModel(dim, SiteNum, [[1]], InCell, InterCell)


if __name__ == '__main__':
    N = 100
    topo_ssh = ssh_model(0.5, 1, 0)
    trivial_ssh = ssh_model(1, 0.5, 0)
    topo_super = topo_ssh.get_supercell([(j,) for j in range(N)], [[100]])
    trivial_super = trivial_ssh.get_supercell([(j,) for j in range(N)], [[100]])

    join_interaction_strength = 10
    join_interaction = [
        [-1, 0, join_interaction_strength, 1],
        [-1, 0, join_interaction_strength, -1],
        [0, -1, join_interaction_strength, 1],
        [0, -1, join_interaction_strength, -1]
    ]

    # join
    topo_topo = topo_super.join(topo_super, 0, join_interaction)
    topo_trivial = topo_super.join(trivial_super, 0, join_interaction)
    trivial_topo = trivial_super.join(topo_super, 0, join_interaction)
    trivial_trivial = trivial_super.join(trivial_super, 0, join_interaction)
    topo_trivial.save_to_file("./data/topo_trivial.txt")

    # solve spectrum
    H = topo_topo.get_bulk_Hamiltonian_dense((0,)) # periodic bc
    # H = topo_topo.get_bulk_Hamiltonian_dense((None,)) # open bc
    eigv,eigvec = LA.eigh(H)
    plt.plot(eigv, '.')
    plt.title('topo - topo')
    plt.show()

    H = topo_trivial.get_bulk_Hamiltonian_dense((0,)) # periodic bc
    eigv,eigvec = LA.eigh(H)
    plt.plot(eigv, '.')
    plt.title('topo - trivial')
    plt.show()

    H = trivial_topo.get_bulk_Hamiltonian_dense((0,)) # periodic bc
    eigv,eigvec = LA.eigh(H)
    plt.plot(eigv, '.')
    plt.title('trivial - topo')
    plt.show()

    H = trivial_trivial.get_bulk_Hamiltonian_dense((0,)) # periodic bc
    eigv,eigvec = LA.eigh(H)
    plt.plot(eigv, '.')
    plt.title('trivial - trivial')
    plt.show()