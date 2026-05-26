'''
author:        wangchenyang <cy-wang21@mails.tsinghua.edu.cn>
date:          2024-05-08
Copyright © Department of Physics, Tsinghua University. All rights reserved
'''

''' Test the c type characteristic polynomial generation '''

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import BerryPy.TightBinding as tb
import numpy as np

def HN_model(u1, v1, u2, v2, u3, v3):
    dim = 1
    site_num = 1
    intra_cell = []
    inter_cell = [
        [0,0,u1,(1,)],
        [0,0,v1,(-1,)],
        [0,0,u2,(2,)],
        [0,0,v2,(-2,)],
        [0,0,u3,(3,)],
        [0,0,v3,(-3,)],
    ]
    return tb.TightBindingModel(
        dim, site_num, [[1]], intra_cell, inter_cell
    )

def test_char_poly():
    u1, v1, u2, v2, u3, v3 = tuple(np.random.randn(6))
    model = HN_model(u1, v1, u2, v2, u3, v3)
    coeffs, degs = model.get_characteristic_polynomial_data()
    print(u1, v1, u2, v2, u3, v3)
    print(coeffs, coeffs - np.array([1, -v3, -v2, -v1, -u1, -u2, -u3]))
    print(degs, degs - np.array([
        [1,0],
        [0,3],
        [0,2],
        [0,1],
        [0,-1],
        [0,-2],
        [0,-3]
    ]))

if __name__ == '__main__':
    test_char_poly()