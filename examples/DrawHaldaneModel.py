''' Warning: this example got something wrong!'''

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from math import cos,sin,pi,sqrt
from cmath import exp
import BerryPy as BP
from BerryPy import TightBinding as TB
from TikzPy import DrawLattice

if not os.path.exists("./Pictures"):
    os.mkdir("Pictures")
# style = r'\tiny '
style = ''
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
    InterCell = [[0, 1, t1, (1, -1)],
                 [0, 1, t1, (0, -1)],
                 [1, 0, t1, (0, 1)],
                 [1, 0, t1, (-1, 1)],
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
    Haldane = TB.TightBindingModel(2,2,Lattice,InCell,InterCell)
    SiteCoord0 = np.array([0,0])
    SiteCoord1 = Haldane.cart2lattice(np.array([0,a/sqrt(3)]))
    Haldane.SiteCoord = [SiteCoord0,SiteCoord1]
    return Haldane

# should truncate in the direction N_perp

def SuperCellType1():
    N = 10
    N_perp = 4
    TriCoords = [(0,0)]
    TriLatticeVec = [[-1,0],
                     [1,1]]
    H0 = Haldane_Hamiltonian(1,1/3,pi/2,a=1)
    H_tri = H0.get_supercell(TriCoords,TriLatticeVec)
    NewCoords = [(j,i) for j in range(1) for i in range(N_perp)]
    NewLatticeVec = [[1,0],
                    [0,N_perp]]

    H_super = H_tri.get_supercell(NewCoords,NewLatticeVec)
    H_trun = H_super.truncate(1)
    SiteCoord_Cart = [H_super.lattice2cart(H_super.SiteCoord[i]) for i in range(H_super.SiteNum)]
    DrawLattice(SiteCoord_Cart, H_super.InCell, tex_name="Triangle_unitcell.tex", N_site=2,
                directory='./Pictures/',font_size=style)

    # print(H_super.SiteCoord)
    H_trun_super = H_super.get_supercell([(j,0) for j in range(N)], [[N,0],
                                                                     [0,1]])
    SiteCoord_Cart = [H_trun_super.lattice2cart(H_trun_super.SiteCoord[i]) for i in range(H_trun_super.SiteNum)]
    DrawLattice(SiteCoord_Cart, H_trun_super.InCell, tex_name="Triangle.tex", N_site=2,
                font_size=style,directory='./Pictures/')


def SuperCellType2():
    N = 10
    N_perp = 3
    NewCoords = [(j, i) for j in range(N_perp) for i in range(N)]
    NewLatticeVec = [[N_perp, 0],
                     [0, N]]

    H0 = Haldane_Hamiltonian(1, 1 / 3, pi / 2, a=1)
    H_super = H0.get_supercell(NewCoords, NewLatticeVec)
    # print(H_super.SiteCoord)
    SiteCoord_Cart = [H_super.lattice2cart(H_super.SiteCoord[i]) for i in range(H_super.SiteNum)]
    DrawLattice(SiteCoord_Cart, H_super.InCell, tex_name="Type2.tex", N_site=2,directory='./Pictures/')

def SuperCellType3():
    H0 = Haldane_Hamiltonian(1, 1 / 3, pi / 2, a=1)
    H_Rect = H0.get_supercell(CoordList=[(0,0),(0,1)],
                              NewLatticeVec=[[1,-1],
                                             [0,2]])


    N = 10
    N_perp = 3
    NewCoords = [(j, i) for j in range(N_perp) for i in range(N)]
    NewLatticeVec = [[N_perp, 0],
                     [0, N]]


    H_super = H_Rect.get_supercell(NewCoords, NewLatticeVec)
    # print(H_super.SiteCoord)
    SiteCoord_Cart = [H_super.lattice2cart(H_super.SiteCoord[i]) for i in range(H_super.SiteNum)]
    DrawLattice(SiteCoord_Cart, H_super.InCell, tex_name="Type3.tex", N_site=2,directory='./Pictures/')

def SuperCellType4():
    H0 = Haldane_Hamiltonian(1, 1 / 3, pi / 2, a=1)
    H_Rect = H0.get_supercell(CoordList=[(0,0),(0,1)],
                              NewLatticeVec=[[-1,1],
                                             [1,1]])


    N = 10
    N_perp = 3
    NewCoords = [(i, j) for j in range(N_perp) for i in range(N)]
    NewLatticeVec = [[N, 0],
                     [0, N_perp]]


    H_super = H_Rect.get_supercell(NewCoords, NewLatticeVec)
    # print(H_super.SiteCoord)
    SiteCoord_Cart = [H_super.lattice2cart(H_super.SiteCoord[i]) for i in range(H_super.SiteNum)]
    DrawLattice(SiteCoord_Cart, H_super.InCell, tex_name="Type4.tex", N_site=4,directory='./Pictures/')

def SuperCellType5():
    H0 = Haldane_Hamiltonian(1, 1 / 3, pi / 2, a=1)
    H_Rect = H0.get_supercell(CoordList=[(0,0),(0,1)],
                              NewLatticeVec=[[1,-1],
                                             [0,2]])


    N = 1
    N_perp = 3
    NewCoords = [(i, j) for j in range(N_perp) for i in range(N)]
    NewLatticeVec = [[N, 0],
                     [0, N_perp]]


    H_super = H_Rect.get_supercell(NewCoords, NewLatticeVec)
    # print(H_super.SiteCoord)
    SiteCoord_Cart = [H_super.lattice2cart(H_super.SiteCoord[i]) for i in range(H_super.SiteNum)]
    DrawLattice(SiteCoord_Cart, H_super.InCell, tex_name="Bearded_unitcell.tex", N_site=4, directory='./Pictures/')

def SuperCellType6():
    H0 = Haldane_Hamiltonian(1, 1 / 3, pi / 2, a=1)
    RectCoords = [(0,0),(0,1),(1,-1)]
    RectLatticeVec = np.array([[1,-1],
                               [0,2]],dtype=int)
    H_Rect = H0.get_supercell_and_eliminate(CoordList=RectCoords,
                                            NewLatticeVec=RectLatticeVec,
                                            eliminate=[((1,-1),0),((0,1),1)])
    # print(H_Rect.LatticeVec)
    N = 10
    N_perp = 4
    NewCoords = [(i, j) for j in range(N_perp) for i in range(1)]
    NewLatticeVec = [[1, 0],
                     [0, N_perp]]

    H_super = H_Rect.get_supercell(NewCoords, NewLatticeVec)
    H_trun = H_super.truncate(1)
    SiteCoord_Cart = [H_super.lattice2cart(H_super.SiteCoord[i]) for i in range(H_super.SiteNum)]
    DrawLattice(SiteCoord_Cart, H_super.InCell, tex_name="Square_zigzag_unitcell.tex", N_site=4,
                font_size=style,directory='./Pictures/')

    # print(H_super.SiteCoord)
    H_trun_super = H_super.get_supercell([(j,0) for j in range(N)], [[N,0],
                                                                     [0,1]])
    SiteCoord_Cart = [H_trun_super.lattice2cart(H_trun_super.SiteCoord[i]) for i in range(H_trun_super.SiteNum)]
    DrawLattice(SiteCoord_Cart, H_trun_super.InCell, tex_name="Square_zigzag.tex", N_site=4, font_size=style
                ,directory='./Pictures/')

def SuperCellType7():
    H0 = Haldane_Hamiltonian(1, 1 / 3, pi / 2, a=1)
    RectCoords = [(0,0),(0,1),(1,-1)]
    RectLatticeVec = np.array([[1,-1],
                               [0,2]],dtype=int)
    H_Rect = H0.get_supercell_and_eliminate(CoordList=RectCoords,
                                            NewLatticeVec=RectLatticeVec,
                                            eliminate=[((1,-1),0),((0,1),1)])
    # print(H_Rect.LatticeVec)
    N = 5
    N_perp = 4
    NewCoords = [(i, j) for j in range(1) for i in range(N_perp)]
    NewLatticeVec = [[N_perp, 0],
                     [0, 1]]

    H_super = H_Rect.get_supercell(NewCoords, NewLatticeVec)
    H_trun = H_super.truncate(0)
    SiteCoord_Cart = [H_super.lattice2cart(H_super.SiteCoord[i]) for i in range(H_super.SiteNum)]
    SiteCoord_Cart = [(p[1],-p[0]) for p in SiteCoord_Cart]
    DrawLattice(SiteCoord_Cart, H_super.InCell, tex_name="Square_armchair_unitcell.tex", N_site=4,
                font_size=style, directory='./Pictures/')

    # print(H_super.SiteCoord)
    H_trun_super = H_super.get_supercell([(0,j) for j in range(N)],[[1,0],
                                                                    [0,N]])
    SiteCoord_Cart = [H_trun_super.lattice2cart(H_trun_super.SiteCoord[i]) for i in range(H_trun_super.SiteNum)]
    SiteCoord_Cart = [(p[1], -p[0]) for p in SiteCoord_Cart]
    DrawLattice(SiteCoord_Cart, H_trun_super.InCell, tex_name="Square_armchair.tex", N_site=4,
                font_size=style, directory='./Pictures/')


def update_all():
    # SuperCellType1()
    SuperCellType2()
    SuperCellType3()
    SuperCellType4()
    SuperCellType5()
    # SuperCellType6()
    # SuperCellType7()

if __name__ == '__main__':
    # update_all()
    SuperCellType5()