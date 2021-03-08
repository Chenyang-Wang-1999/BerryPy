import numpy as np
from math import cos,sin,pi,sqrt
from cmath import exp
from TightBounding import TightBoundingModel
import matplotlib.pyplot as plt
import cmath
import MatrixSolver as MS
import BerrySolver as BS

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
    Haldane = TightBoundingModel(2,2,Lattice,InCell,InterCell)
    SiteCoord0 = np.array([0,0])
    SiteCoord1 = Haldane.cart2lattice(np.array([0,a/sqrt(3)]))
    Haldane.SiteCoord = [SiteCoord0,SiteCoord1]
    return Haldane

def Haldane_bulk_Hamiltonian(k,t1,t2,phi,M,a):
    Haldane = Haldane_Hamiltonian(t1,t2,phi,M,a)
    return Haldane.get_bulk_Hamiltonian(k).todense()


# def hamiltonian(k1, k2, M, t1, t2, phi, a=1/sqrt(3)):  # Haldane哈密顿量(a为原子间距，不赋值的话默认为1/sqrt(3)）
#     # 初始化为零矩阵
#     h0 = np.zeros((2, 2))*(1+0j)   # 乘(1+0j)是为了把h0转为复数
#     h1 = np.zeros((2, 2))*(1+0j)
#     h2 = np.zeros((2, 2))*(1+0j)
#
#     # 质量项(mass term), 用于打开带隙
#     h0[0, 0] = M
#     h0[1, 1] = -M
#
#     # 最近邻项
#     h1[1, 0] = t1*(cmath.exp(-1j*k2*a)+cmath.exp(-1j*sqrt(3)/2*k1*a+1j/2*k2*a)+cmath.exp(1j*sqrt(3)/2*k1*a+1j/2*k2*a))
#     h1[0, 1] = h1[1, 0].conj()
#
#     # 最近邻项也可写成这种形式
#     # h1[1, 0] = t1+t1*cmath.exp(1j*sqrt(3)/2*k1*a-1j*3/2*k2*a)-t1*cmath.exp(-1j*sqrt(3)/2*k1*a-1j*3/2*k2*a)
#     # h1[0, 1] = h1[1, 0].conj()
#
#     # 次近邻项
#     h2[0, 0] = t2*cmath.exp(1j*phi)*(cmath.exp(1j*sqrt(3)*k1*a)+cmath.exp(-1j*sqrt(3)/2*k1*a+1j*3/2*k2*a)+cmath.exp(-1j*sqrt(3)/2*k1*a-1j*3/2*k2*a))
#     h2[1, 1] = t2*cmath.exp(-1j*phi)*(cmath.exp(1j*sqrt(3)*k1*a)+cmath.exp(-1j*sqrt(3)/2*k1*a+1j*3/2*k2*a)+cmath.exp(-1j*sqrt(3)/2*k1*a-1j*3/2*k2*a))
#
#     matrix = h0 + h1 + h2 + h2.transpose().conj()
#     return matrix

def SSH(v,w):
    dim = 1
    InCell = [[0,1,v],
              [1,0,v]]
    # InterCell = [[1,0,w,(1,),True],
    #              [0,1,w,(1,),False],
    #              [0,1,w,(-1,),True],
    #              [1,0,w,(-1,),False]]
    InterCell = [[1,0,w,(1,)],
                 [0,1,w,(-1,)]]
    LatticeVec = [[1]]
    return TightBoundingModel(dim,2,LatticeVec,InCell,InterCell)

def HaldaneChern(bs:BS.BerrySolver):
    N_grid = 20
    k2, k1 = np.meshgrid(np.linspace(-0.5, 0.5, N_grid), np.linspace(-0.5, 0.5, N_grid))
    ParamsGrid = np.zeros((2, N_grid, N_grid))
    ParamsGrid[0, :, :] = k1
    ParamsGrid[1, :, :] = k2
    bs = BS.BerrySolver(ms, 'HaldaneModel')
    Berry = bs.Curvature(ParamsGrid, 0)[0]
    Chern = Berry.sum() / (2 * pi)
    return Chern

def Haldane_bands(ms:MS.MatrixSolver):
    # Band structure
    N = 99 + 4
    Gamma = [0, 0]
    M = [1 / 2, 0]
    K = [2 / 3, 1 / 3]
    HighSymPoints = np.array([Gamma, M, K, Gamma])
    kn = np.linspace(0, 3, N)
    HighSymLine = [np.interp(kn, np.array([0, 1, 2, 3]), HighSymPoints[:, i]) for i in range(2)]
    HighSymLine = np.vstack(HighSymLine)
    # HighSymLine_cart = H.reciprocal2cart(HighSymLine)
    # 
    # plt.plot(HighSymLine_cart[0,:],HighSymLine_cart[1,:],'r')
    # plt.axis('equal')
    # plt.show()
    E = np.zeros((2, N))
    ms = MS.MatrixSolver(H.get_bulk_Hamiltonian_dense, True, 2, hermitian=True)
    for i in range(N):
        E[:, i] = ms.run(HighSymLine[:, i])[2]
    fig = plt.figure(1)
    ax = fig.gca()
    plt.plot(kn, E.transpose())
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels([r'$\Gamma$', 'M', 'K', r'$\Gamma$'])
    plt.show()


if __name__ == '__main__':
    # t1 = 1
    # t2 = 0
    # phi = 2*pi/3
    # a = 1
    # M = 0
    # H = Haldane_Hamiltonian(t1,t2,phi,M,a)
    #
    #
    # for k in np.linspace(-0.5,0.5,10):
    #     H1 = H.get_bulk_Hamiltonian([0.1,k])
    #     k_cart = H.reciprocal2cart(np.array([0.1,k]))
    #     H2 = hamiltonian(k_cart[0],k_cart[1],M,t1,t2,phi,a/sqrt(3))
    #     print(H1)
    #     print(H2)
    #     print(np.max(np.abs(H2-H1)))
    #     print("-----------")
    # #
    # # w = 1
    # # v = 0.5
    # # H_ssh = SSH(v,w)
    # # for k in np.linspace(0,0.5,10):
    # #     H1 = H_ssh.get_bulk_Hamiltonian([k])
    # #     H2 = np.array([[0,v+w*exp(-1j*2*pi*k)],
    # #                    [v+w*exp(1j*2*pi*k),0]])
    # #     print(H1.todense())
    # #     print(H2)
    # #     print("------------------")

    N_phi = 50
    N_M = 50
    t1 = 1
    t2 = 1/3
    phi = np.linspace(-pi,pi,N_phi)
    M = np.linspace(-3*sqrt(3),3*sqrt(3),N_M)*t2
    Phi_Grid,M_Grid = np.meshgrid(phi,M)
    C_Grid = np.zeros_like(Phi_Grid)
    for i in range(N_M):
        for j in range(N_phi):
            H = Haldane_Hamiltonian(t1,t2,Phi_Grid[i,j],M_Grid[i,j],a=1)
            ms = MS.MatrixSolver(H.get_bulk_Hamiltonian_dense,
                                 True,
                                 2,
                                 hermitian=True)
            bs = BS.BerrySolver(ms,"HaldaneModel")
            C_Grid[i,j] = HaldaneChern(bs)
            print('Phi = %.3f pi, M/t2 = %.3f, C = %.3f'%(Phi_Grid[i,j]/pi,M_Grid[i,j]/t2,
                                                       C_Grid[i,j]))
    pcl = plt.pcolor(Phi_Grid/pi,M_Grid,C_Grid)
    plt.xlabel(r'$\phi (\pi)$')
    plt.ylabel(r'$M/t_2$')
    plt.colorbar(pcl)
    plt.show()
    bs.SaveCsv(C_Grid,'ChernGrid.csv')