'''
author:        wangchenyang <cy-wang21@mails.tsinghua.edu.cn>
date:          2024-10-01
Copyright © Department of Physics, Tsinghua University. All rights reserved

Test quasi-1D GBZ calculation
Example from 2D_skin_effect/puncture-calculation/HN-model.py
'''

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from BerryPy import TightBinding as tb
import matplotlib.pyplot as plt


def HN_model_tightbinding(Jx1, Jx2, Jy1, Jy2) -> tb.TightBindingModel:
    inter_cell = [
        [0, 0, Jx1, (1,0)],
        [0, 0, Jx2, (-1,0)],
        [0, 0, Jy1, (0,1)],
        [0, 0, Jy2, (0,-1)]
    ]
    return tb.TightBindingModel(2, 1, np.array([[1,0],[0,1]]), [], inter_cell, [[0,0]])


def paper_quasi_1D_GBZ_11():
    Jx1 = 1 + 1j
    Jx2 = 1.5 + 1.2j
    Jy1 = -1 + 1j
    Jy2 = -1.2 - 0.5j

    N = 20
    model = HN_model_tightbinding(Jx1, Jx2, Jy1, Jy2)
    model = model.get_supercell(
        [(0,0)],
        np.array([
            [1,0],
            [1,1]
        ], dtype=int)
    )

    model_super = model.get_supercell(
        [(0,j) for j in range(N)],
        np.array([
            [1, 0], 
            [0, N]
        ], dtype=int)
    )
    model_super = model_super.truncate(1)
    flag, E, beta = model_super.get_GBZ(N_process=12)

    plt.plot(E.real, E.imag, '.')
    plt.show()


paper_quasi_1D_GBZ_11()
