import numpy as np
from scipy import linalg as LA
from BerryPy import BerrySolver as BS
from math import pi
import matplotlib.pyplot as plt
import meep as mp
from meep.mpb import ModeSolver

from enum import Enum


class PolarMode(Enum):
    All = 0
    TE = 1
    TM = 2


class MPBSolver:
    # Hamiltonian: function from parametric space to Hamiltonian
    speed: bool  # Solver speed. For large matrix, speed = fast
    dim: int  # Dimension of parametric space
    mode: PolarMode
    epsilon_isotropic: bool # whether epsilon is isotropic
    mu_isotropic: bool # whether mu is isotropic
    epsilon_diag: bool # whether epsilon is diagonal
    mu_diag: bool # whether mu is diagonal
    ms: ModeSolver
    save_func = lambda fname,X:np.savetxt(fname,X,delimiter=',')
    sqrepsilonxx: np.ndarray
    sqrepsilonyy: np.ndarray
    sqrepsilonzz: np.ndarray
    sqrepsilonxy: np.ndarray
    sqrepsilonxz: np.ndarray
    sqrepsilonyz: np.ndarray
    sqrmuxx: np.ndarray
    sqrmuyy: np.ndarray
    sqrmuzz: np.ndarray
    sqrmuxy: np.ndarray
    sqrmuxz: np.ndarray
    sqrmuyz: np.ndarray

    def __init__(self, Hamiltonian, speed, dim, mode:PolarMode,
                 epsilon_isotropic:bool = True,
                 epsilon_diag:bool = True,
                 mu_isotropic:bool = True,
                 mu_diag:bool = True):
        self.Hamiltonian = Hamiltonian
        self.speed = speed
        self.dim = dim
        self.mode = mode
        self.epsilon_isotropic = epsilon_isotropic
        self.epsilon_diag = epsilon_diag
        self.mu_isotropic = mu_isotropic
        self.mu_diag = mu_diag

    def filename(self, params, band):
        return ''

    def run(self,params,bands,save:bool = True):
        max_band = max(bands)*2
        if(save==False):
            print("Warning: only slow solver supported!")
        self.ms = self.Hamiltonian(params)
        self.ms.num_bands = max_band
        self.get_sqrt_constutitional()
        CurrNameFunc = lambda k_point,which_band:self.filename(params,which_band)
        saveFunc = lambda ms,which_band:save_eigen_modes(ms,which_band,self,CurrNameFunc)

        # run
        if(self.mode == PolarMode.TM):
            self.ms.run_tm(saveFunc)
        else:
            self.ms.run_te(saveFunc)

    def batch_run(self,params, max_band, kx,ky,kz,
                  kxind:int = 0,
                  kyind:int = -1,
                  kzind:int = -1):
        self.ms = self.Hamiltonian(params)
        k_points = [mp.Vector3(kx[i],ky[i],kz[i]) for i in range(kx.__len__())]
        self.ms.k_points = k_points
        self.ms.num_bands = max_band
        self.get_sqrt_constutitional()
        CurrNameFunc = lambda k_point,which_band:NameFunction(k_point,which_band,params,kxind,kyind,kzind,self.filename)
        saveFunc = lambda ms,which_band:save_eigen_modes(ms,which_band,self,CurrNameFunc)

        # run
        if(self.mode == PolarMode.TM):
            self.ms.run_tm(saveFunc)
        else:
            self.ms.run_te(saveFunc)

    def get_sqrt_constutitional(self):
        # Calculate the sqrt of constitutional tensor
        if(self.ms):
            pass
        else:
            raise ValueError("Please set mode solver first")
        if(self.mode == PolarMode.TM):
            self.ms.init_params(mp.EVEN_Z,False)
        else:
            self.ms.init_params(mp.ODD_Z,False)

        # get epsilon
        epsilonxx = self.ms.get_epsilon_tensor(0,0,0,0)
        if(not self.epsilon_isotropic):
            epsilonyy = self.ms.get_epsilon_tensor(1,1,0,0)
            epsilonzz = self.ms.get_epsilon_tensor(2,2,0,0)
        if(not self.epsilon_diag):
            epsilonxy = self.ms.get_epsilon_tensor(0,1,0,0) + 1j*self.ms.get_epsilon_tensor(0,1,1,0)
            epsilonxz = self.ms.get_epsilon_tensor(0,2,0,0) + 1j*self.ms.get_epsilon_tensor(0,2,1,0)
            epsilonyz = self.ms.get_epsilon_tensor(1,2,0,0) + 1j*self.ms.get_epsilon_tensor(1,2,1,0)

        # Calculate sqrt
        if(self.epsilon_isotropic):
            self.sqrepsilonxx = np.sqrt(epsilonxx)
        elif(self.epsilon_diag):
            self.sqrepsilonxx = np.sqrt(epsilonxx)
            self.sqrepsilonyy = np.sqrt(epsilonyy)
            self.sqrepsilonzz = np.sqrt(epsilonzz)
        else:
            M,N = epsilonxx.shape
            self.sqrepsilonxx = np.zeros((M,N),dtype=float)
            self.sqrepsilonyy = np.zeros((M,N),dtype=float)
            self.sqrepsilonzz = np.zeros((M,N),dtype=float)
            self.sqrepsilonxy = np.zeros((M,N),dtype=complex)
            self.sqrepsilonxz = np.zeros((M,N),dtype=complex)
            self.sqrepsilonyz = np.zeros((M,N),dtype=complex)
            for m in range(M):
                for n in range(N):
                    epsilon_tensor = np.array([
                        [epsilonxx[m,n], epsilonxy[m,n], epsilonxz[m,n]],
                        [epsilonxy[m,n].conjugate(),epsilonyy[m,n],epsilonyz[m,n]],
                        [epsilonxz[m,n].conjugate(),epsilonyz[m,n].conjugate,epsilonzz[m,n]]
                    ])
                    sqrt_tensor = Hermi_posi_sqrt(epsilon_tensor)
                    self.sqrepsilonxx[m,n] = sqrt_tensor[0,0]
                    self.sqrepsilonyy[m,n] = sqrt_tensor[1,1]
                    self.sqrepsilonzz[m,n] = sqrt_tensor[2,2]
                    self.sqrepsilonxy[m,n] = sqrt_tensor[0,1]
                    self.sqrepsilonxz[m,n] = sqrt_tensor[0,2]
                    self.sqrepsilonyz[m,n] = sqrt_tensor[1,2]

        # same for mu
        # get mu
        epsilonxx = self.ms.get_mu_tensor(0, 0, 0, 0)
        if (not self.mu_isotropic):
            epsilonyy = self.ms.get_mu_tensor(1, 1, 0, 0)
            epsilonzz = self.ms.get_mu_tensor(2, 2, 0, 0)
        if (not self.mu_diag):
            epsilonxy = self.ms.get_mu_tensor(0, 1, 0, 0) + 1j * self.ms.get_mu_tensor(0, 1, 1, 0)
            epsilonxz = self.ms.get_mu_tensor(0, 2, 0, 0) + 1j * self.ms.get_mu_tensor(0, 2, 1, 0)
            epsilonyz = self.ms.get_mu_tensor(1, 2, 0, 0) + 1j * self.ms.get_mu_tensor(1, 2, 1, 0)

        # Calculate sqrt
        if (self.mu_isotropic):
            self.sqrmuxx = np.sqrt(epsilonxx)
        elif (self.mu_diag):
            self.sqrmuxx = np.sqrt(epsilonxx)
            self.sqrmuyy = np.sqrt(epsilonyy)
            self.sqrmuzz = np.sqrt(epsilonzz)
        else:
            M, N = epsilonxx.shape
            self.sqrmuxx = np.zeros((M, N), dtype=float)
            self.sqrmuyy = np.zeros((M, N), dtype=float)
            self.sqrmuzz = np.zeros((M, N), dtype=float)
            self.sqrmuxy = np.zeros((M, N), dtype=complex)
            self.sqrmuxz = np.zeros((M, N), dtype=complex)
            self.sqrmuyz = np.zeros((M, N), dtype=complex)
            for m in range(M):
                for n in range(N):
                    mu_tensor = np.array([
                        [epsilonxx[m, n], epsilonxy[m, n], epsilonxz[m, n]],
                        [epsilonxy[m, n].conjugate(), epsilonyy[m, n], epsilonyz[m, n]],
                        [epsilonxz[m, n].conjugate(), epsilonyz[m, n].conjugate(), epsilonzz[m, n]]
                    ])
                    sqrt_tensor = Hermi_posi_sqrt(mu_tensor)
                    self.sqrmuxx[m, n] = sqrt_tensor[0, 0].real
                    self.sqrmuyy[m, n] = sqrt_tensor[1, 1].real
                    self.sqrmuzz[m, n] = sqrt_tensor[2, 2].real
                    self.sqrmuxy[m, n] = sqrt_tensor[0, 1]
                    self.sqrmuxz[m, n] = sqrt_tensor[0, 2]
                    self.sqrmuyz[m, n] = sqrt_tensor[1, 2]

def NameFunction(k_point:mp.Vector3,which_band,params,kxind,kyind,kzind,namefun):
    if(kxind >= 0):
        params[kxind] = k_point.x
    if(kxind >= 0):
        params[kyind] = k_point.y
    if(kzind >= 0):
        params[kzind] = k_point.z
    return namefun(params,which_band)

def save_eigen_modes(ms:ModeSolver,which_band:int,mpbs:MPBSolver,NameFunction):
    curr_kpoint = ms.current_k
    curr_name = NameFunction(curr_kpoint,which_band)
    Efield = ms.get_efield(which_band,bloch_phase=False)
    Hfield = ms.get_hfield(which_band,bloch_phase=False)
    if(mpbs.epsilon_isotropic):
        uEx = Efield[:,:,0,0]*mpbs.sqrepsilonxx
        uEy = Efield[:,:,0,1]*mpbs.sqrepsilonxx
        uEz = Efield[:,:,0,2]*mpbs.sqrepsilonxx
    elif(mpbs.epsilon_diag):
        uEx = Efield[:, :,0, 0] * mpbs.sqrepsilonxx
        uEy = Efield[:, :,0, 1] * mpbs.sqrepsilonyy
        uEz = Efield[:, :,0, 2] * mpbs.sqrepsilonzz
    else:
        uEx = Efield[:,:,0,0]*mpbs.sqrepsilonxx +\
              Efield[:,:,0,1]*mpbs.sqrepsilonxy.conjugate() +\
              Efield[:,:,0,2]*mpbs.sqrepsilonxz.conjugate()
        uEy = Efield[:, :, 0, 0] * mpbs.sqrepsilonxy + \
              Efield[:, :, 0, 1] * mpbs.sqrepsilonyy + \
              Efield[:, :, 0, 2] * mpbs.sqrepsilonyz.conjugate()
        uEz = Efield[:, :, 0, 0] * mpbs.sqrepsilonxz + \
              Efield[:, :, 0, 1] * mpbs.sqrepsilonyz + \
              Efield[:, :, 0, 2] * mpbs.sqrepsilonzz
    if (mpbs.mu_isotropic):
        uHx = Hfield[:, :, 0, 0] * mpbs.sqrmuxx
        uHy = Hfield[:, :, 0, 1] * mpbs.sqrmuxx
        uHz = Hfield[:, :, 0, 2] * mpbs.sqrmuxx
    elif (mpbs.mu_diag):
        uHx = Hfield[:, :, 0, 0] * mpbs.sqrmuxx
        uHy = Hfield[:, :, 0, 1] * mpbs.sqrmuyy
        uHz = Hfield[:, :, 0, 2] * mpbs.sqrmuzz
    else:
        uHx = Hfield[:, :, 0, 0] * mpbs.sqrmuxx + \
              Hfield[:, :, 0, 1] * mpbs.sqrmuxy.conjugate() + \
              Hfield[:, :, 0, 2] * mpbs.sqrmuxz.conjugate()
        uHy = Hfield[:, :, 0, 0] * mpbs.sqrmuxy + \
              Hfield[:, :, 0, 1] * mpbs.sqrmuyy + \
              Hfield[:, :, 0, 2] * mpbs.sqrmuyz.conjugate()
        uHz = Hfield[:, :, 0, 0] * mpbs.sqrmuxz + \
              Hfield[:, :, 0, 1] * mpbs.sqrmuyz + \
              Hfield[:, :, 0, 2] * mpbs.sqrmuzz
    U = np.vstack([uEx,uEy,uEz,uHx,uHy,uHz])
    mpbs.save_func(curr_name + 'LEigV.csv',U)
    mpbs.save_func(curr_name + 'REigV.csv',U)
    mpbs.save_func(curr_name + 'EigVal.csv',ms.all_freqs)


def Diag_sqrt(M:np.ndarray):
    return np.sqrt(M)

def Hermi_posi_sqrt(M:np.ndarray):
    # calculate the square root of Hermitian positive-definite matrix
    Lambda,U = LA.eigh(M)
    Msqr = U.dot(np.diag(np.sqrt(Lambda))).dot(U.transpose().conjugate())
    # print((Msqr.dot(Msqr)-M).__abs__().max())
    return Msqr

