'''
author:        wangchenyang <cy-wang21@mails.tsinghua.edu.cn>
date:          2025-11-30 23:13:57
Copyright © Department of Physics, Tsinghua University. All rights reserved
'''

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import BerryPy.TightBinding as tb
from math import sin, cos, sqrt, pi
from cmath import log, exp
from scipy import sparse
from scipy.sparse import linalg as spla

def Haldane_Hamiltonian(t1,t2,phi,M=0,a = 1/sqrt(3)):
    # White 0, black 1
    # Lattice vectors
    a1 = [a,0]
    a2 = [a*cos(pi/3),a*sin(pi/3)]
    Lattice = np.array([a1,a2]).transpose()
    # Nearest
    IntraCell = [[0,0,M],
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
    Haldane = tb.TightBindingModel(2,2,Lattice,IntraCell,InterCell)
    SiteCoord0 = np.array([0,0])
    SiteCoord1 = Haldane.cart2lattice(np.array([0,a/sqrt(3)]))
    Haldane.SiteCoord = [SiteCoord0,SiteCoord1]
    return Haldane


def test_derivative():
    '''Compare the derivative and numerical differeces of the bulk Hamiltonian'''
    t1, t2, phi = np.random.randn(3)
    model = Haldane_Hamiltonian(t1,t2,phi)
    beta = np.random.randn(2) + 1j * np.random.randn(2)
    dbeta = 1e-3 * (np.random.randn(2) + 1j * np.random.randn(2))
    H0 = model.get_bulk_Hamiltonian_complex(beta)
    H1 = model.get_bulk_Hamiltonian_complex(beta+dbeta)
    dH_1 = model.get_bulk_Hamiltonian_diff(beta, (1, 0))
    dH_2 = model.get_bulk_Hamiltonian_diff(beta, (0, 1))

    print(H0.todense() - model.get_bulk_Hamiltonian_diff(beta, (0, 0)).todense())

    diff_num = H1 - H0
    diff_theory = dH_1 * dbeta[0] + dH_2 * dbeta[1]
    print(diff_num.todense())
    print(diff_theory.todense())
    print(spla.norm(diff_num - diff_theory) / np.linalg.norm(dbeta))


def test_derivative_2():
    '''Compare the derivative and numerical differeces of the bulk Hamiltonian'''
    t1, t2, phi = np.random.randn(3)
    diff_orders = np.random.randint(0, 5, size=2)
    model = Haldane_Hamiltonian(t1,t2,phi)
    beta = np.random.randn(2) + 1j * np.random.randn(2)
    dbeta = 1e-3 * (np.random.randn(2) + 1j * np.random.randn(2))

    H0 = model.get_bulk_Hamiltonian_diff(beta, diff_orders)
    H1 = model.get_bulk_Hamiltonian_diff(beta + dbeta, diff_orders)
    dH_1 = model.get_bulk_Hamiltonian_diff(beta, (diff_orders[0] + 1, diff_orders[1]))
    dH_2 = model.get_bulk_Hamiltonian_diff(beta, (diff_orders[0], diff_orders[1] + 1))

    diff_num = H1 - H0
    diff_theory = dH_1 * dbeta[0] + dH_2 * dbeta[1]
    print(diff_num.todense())
    print(diff_theory.todense())
    print(spla.norm(diff_num - diff_theory) / np.linalg.norm(dbeta))


if __name__ == '__main__':
    # test_derivative()
    test_derivative_2()