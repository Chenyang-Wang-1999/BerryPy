'''
author:        wangchenyang <cy-wang21@mails.tsinghua.edu.cn>
date:          2024-04-15
Copyright © Department of Physics, Tsinghua University. All rights reserved
'''

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import BerryPy.TightBinding as tb
import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg as la

def ssh_model(t1, t2, gamma) -> tb.TightBindingModel:
    dim = 1
    site_num = 2
    intra_cell = [
        [0, 1, t1 - gamma/2],
        [1, 0, t1 + gamma/2]
    ]
    inter_cell = [
        [1, 0, t2, (1,)],
        [0, 1, t2, (-1,)]
    ]
    coords = [[0,], [0.5,]]
    return tb.TightBindingModel(
        dim, site_num, [[1]], intra_cell, inter_cell, coords
    )

def test_scaling():
    N = 500
    t1 = 1
    t2 = 0.5
    gamma = 0.2
    model = ssh_model(t1, t2, gamma)
    flag1, E1, beta1 = model.get_GBZ()
    plt.figure(1)
    plt.plot(beta1.real, beta1.imag, 'r.')
    plt.figure(2)
    plt.plot(E1.real, E1.imag, 'r.')

    r = np.sqrt((t1 - gamma/2) / (t1 + gamma/2))
    # r = (abs((t1 - gamma) / (t1 + gamma))) ** (1/8)
    # model_transformed = model.locally_transform(
    #     np.diag([1,r])
    # )
    model_scaled = model.get_exponentially_scaled_system((r,))
    flag2, E2, beta2 = model_scaled.get_GBZ()
    plt.figure(1)
    plt.plot(beta2.real, beta2.imag, 'b.')
    plt.figure(2)
    plt.plot(E2.real, E2.imag, 'bx')
    plt.show()
    print(model.InCell)
    print(model.InterCell)
    print(model_scaled.InCell)
    print(model_scaled.InterCell)

if __name__ == '__main__':
    test_scaling()