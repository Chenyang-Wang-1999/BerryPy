import numpy as np
from math import cos,sin,pi,sqrt
from cmath import exp
from TightBounding import TightBoundingModel
import matplotlib.pyplot as plt
import cmath
import MatrixSolver as MS
import BerrySolver as BS
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from matplotlib import cm
import datetime
import sys
import multiprocessing
from multiprocessing import freeze_support

# class Logger(object):
#     def __init__(self):
#         self.terminal = sys.stdout
#         t = datetime.datetime.now()
#         fname = t.strftime('%Y%m%d_%H%M%S.txt')
#         self.log = open(fname,"a")
#
#     def write(self, message):
#         self.terminal.write(message)
#         self.log.write(message)
#
# sys.stdout = Logger()

def Haldane_Surface(H:TightBoundingModel):
    N_grid = 20
    k2, k1 = np.meshgrid(np.linspace(-0.5, 0.5, N_grid), np.linspace(-0.5, 0.5, N_grid))
    hx = np.zeros_like(k1)
    hy = np.zeros_like(k1)
    hz = np.zeros_like(k1)
    for i in range(N_grid):
        for j in range(N_grid):
            H_dense = H.get_bulk_Hamiltonian_dense([k1[i, j], k2[i, j]])
            hx[i, j] = H_dense[0, 1].real
            hy[i, j] = - H_dense[0, 1].imag
            hz[i, j] = H_dense[0, 0]
    fig = plt.figure(1)
    ax = Axes3D(fig)
    my_map = cm.ScalarMappable(cmap=cm.rainbow)
    my_map.set_clim(vmin=k1.min(), vmax=k1.max())
    my_map.set_array(k1)
    ax.plot_surface(hx,hy,hz,facecolors=my_map.to_rgba(k1))
    ax.plot3D([0,0],[-2,2],[0,0],'r')
    ax.plot3D([-2,2],[0,0],[0,0],'r')
    ax.plot3D([0,0],[0,0],[-2,2],'r')
    # mlab.plot3d([0,0],[-10,10],[0,0],color = (1,0,0))
    # mlab.plot3d([0,0],[0,0],[-10,10],color = (1,0,0))
    # mlab.mesh(hx, hy, hz, scalars=k1)
    # mlab.xlabel('x')
    # mlab.ylabel('y')
    # mlab.zlabel('z')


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
                 # [1,1,t2*exp(1j*phi),(1,0)],
                 # [1,1,t2*exp(1j*phi),(-1,1)],
                 # [1,1,t2*exp(1j*phi),(0,-1)],
                 # [1, 1, t2 * exp(-1j * phi), (-1, 0)],
                 # [1, 1, t2 * exp(-1j * phi), (0, 1)],
                 # [1, 1, t2 * exp(-1j * phi), (1, -1)],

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
    Berry = bs.Curvature(ParamsGrid, 0)[0]
    return Berry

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
    if(ms.hermitian):
        E = np.zeros((2, N))
    else:
        E = np.zeros((2,N),dtype=complex)
    for i in range(N):
        E[:, i] = ms.run(HighSymLine[:, i])[2]
    fig = plt.figure(1)
    if(ms.hermitian):
        ax1 = plt.axes()
    else:
        ax1 = plt.subplot(1,2,1)
    fig.add_axes(ax1)
    ax1.plot(kn, E.transpose().real)
    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xticklabels([r'$\Gamma$', 'M', 'K', r'$\Gamma$'])
    if(not ms.hermitian):
        ax2 = plt.subplot(1,2,2)
        fig.add_axes(ax2)
        ax2.plot(kn, E.transpose().imag)
        ax2.set_xticks([0, 1, 2, 3])
        ax2.set_xticklabels([r'$\Gamma$', 'M', 'K', r'$\Gamma$'])
        ax2.set_title('Imag')
        ax1.set_title('Real')
    return fig

def run_all_Cherns(argin):
    t1 = 1
    M = argin[0]
    t2 = argin[1]
    N_Phi = argin[2]
    phi = np.linspace(-pi, pi, N_Phi)
    C_Grid = np.zeros_like(phi)
    for j in range(N_Phi):
        H = Haldane_Hamiltonian(t1, t2, phi[j],M,a=1)
        # Haldane_Surface(H)
        # plt.show()
        # ms = MS.MatrixSolver(H.get_bulk_Hamiltonian_dense,
        #                      True,
        #                      2)
        # # fig = Haldane_bands(ms)
        # # plt.text(0,0,'r = %.3f , M/t2 = %.3f'%(R_Grid[i,j],M_Grid[i,j]/t2))
        # # # set_label('r = %.3f , M/t2 = %.3f'%(R_Grid[i,j],M_Grid[i,j]/t2))
        # # plt.show()
        #
        ms = MS.MatrixSolver(H.get_bulk_Hamiltonian_dense,
                             True,
                             2,
                             hermitian=True)
        bs = BS.BerrySolver(ms, "OpticalCouplingHaldaneModel_t2%.3f" % (t2),
                            no_time=True)
        Berry = HaldaneChern(bs)
        C_Grid[j] = Berry.sum() / (2 * pi)
        bs.SaveCsv(Berry, "Berry_phi%.3fpi_M%.3f_t2%.3f.csv" % (phi[j] / pi,M, t2))
        print('phi = %.3fpi, M/t2 = %.3f, C = %.3f' % (phi[j] / pi,M / t2,
                                                       C_Grid[j]))
    return C_Grid

if __name__ == '__main__':
    freeze_support()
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

    t2 = 1/3
    N_Phi = int(input('N phi:'))
    N_M = int(input('N M'))
    n_process = int(input('N process:'))
    M = np.linspace(-3*sqrt(3),3*sqrt(3),N_M)*t2
    Phi_Grid, M_Grid = np.meshgrid(np.linspace(-pi,pi,N_Phi),M)
    parainputs = [(m,t2,N_Phi) for m in M]
    pool = multiprocessing.Pool(processes=n_process)
    C_list = pool.map(run_all_Cherns,parainputs)
    C_Grid = np.vstack(C_list)
    # parafun(0.5)
    pcl = plt.pcolor(Phi_Grid / pi, M_Grid, C_Grid,cmap='seismic_r',
                     vmin=-C_Grid.__abs__().max(),vmax=C_Grid.__abs__().max())
    plt.xlabel(r'$\phi (\pi)$')
    plt.ylabel(r'$M/t_2$')
    plt.colorbar(pcl)
    plt.show()
    H = Haldane_Hamiltonian(1,0, 0,0,
    a = 1)

    ms = MS.MatrixSolver(H.get_bulk_Hamiltonian_dense,
                         True,
                         2,
                         hermitian=True)
    bs = BS.BerrySolver(ms, "OpticalCouplingHaldaneModel_t2%.3f" % (t2),
                        no_time=True)
    bs.SaveCsv(C_Grid, 'Chern_Grid.csv')
    bs.SaveCsv(M_Grid, 'M_Grid.csv')
    bs.SaveCsv(Phi_Grid,"Phi_Grid.csv")
