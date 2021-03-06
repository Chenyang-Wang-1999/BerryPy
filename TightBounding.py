import numpy as np
from math import sin,cos,sqrt,pi
from cmath import exp,log
import scipy.linalg as LA
import scipy.sparse as sparse
import scipy.sparse.linalg as SPLA

class TightBoundingModel:
    dim: int
    LatticeVec: np.ndarray  # In column vectors
    ReciproticalVec: np.ndarray # In column vectors
    InCell: list        # In cell coupling
    # In cell coupling format
    # [from No, to No, coupling strength]
    InterCell: list     # Inter cell coupling
    # Inter cell coupling strength
    # [from No, to No, coupling strength, cell index(u,v,w), forward(True) or backward(False)]
    # Forward: from (0,0,0) to (u,v,w); Backward: from (u,v,w) to (0,0,0)
    SiteNum: int        # Number of Site
    def __init__(self,dim:int,SiteNum:int,LatticeVec,InCell:list = [], InterCell:list = []):
        self.dim = dim
        self.LatticeVec = np.array(LatticeVec)
        self.InCell = InCell
        self.InterCell = InterCell
        self.SiteNum = SiteNum
        self.ReciproticalVec = 2*pi*LA.inv(self.LatticeVec.transpose())
        if(self.dim != self.LatticeVec.__len__()):
            print("Warning: dimension and number of lattice vectors does not match!")
            self.dim = self.LatticeVec.__len__()

    def cart2lattice(self,cart:np.ndarray):
        return np.dot(self.ReciproticalVec.transpose()/(2*pi),cart)

    def lattice2cart(self,lattice:np.ndarray):
        return np.dot(self.LatticeVec,lattice)

    def reciprocal2cart(self,reciprocal:np.ndarray):
        return np.dot(self.ReciproticalVec,reciprocal)

    def cart2reciprocal(self,cart:np.ndarray):
        return np.dot(self.LatticeVec.transpose()/(2*pi),cart)

    def get_bulk_Hamiltonian(self,k):
        # get bulk Hamiltonian, dense matrix
        # k in lattice vector coordinates
        I = []
        J = []
        V = []
        for item in self.InCell:
            I.append(item[0])
            J.append(item[1])
            V.append(item[2])
        for item in self.InterCell:
            CellIndex = np.array(item[3])
            Forward = item[4]
            PhaseShift = 1
            # phase = exp(-ikr) = exp(-i(k1*b1 + k2*b2 + k3*b3)(u*a1 + v*a2 + w*a3))
            #       = exp(-2*pi*i(k1*u + k2*v + k3*w))
            for i in range(self.dim):
                PhaseShift *= exp(-2*pi*1j*(CellIndex[i]*k[i]))
            if(not Forward):
                PhaseShift = PhaseShift.conjugate()
            I.append(item[0])
            J.append(item[1])
            V.append(item[2]*PhaseShift)
        I_arr = np.array(I,dtype=int)
        J_arr = np.array(J,dtype=int)
        V_arr = np.array(V,dtype=np.complex)
        H_sparseMat = sparse.coo_matrix((V_arr,(I_arr,J_arr)),shape=(self.SiteNum,self.SiteNum))
        return H_sparseMat.todense()