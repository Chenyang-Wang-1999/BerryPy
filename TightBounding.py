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
    SiteCoord: list     # Coordinate of site
    def __init__(self,dim:int,SiteNum:int,LatticeVec,InCell:list = [], InterCell:list = [],
                 SiteCoord = None):
        self.dim = dim
        self.LatticeVec = np.array(LatticeVec)
        self.InCell = InCell
        self.InterCell = InterCell
        self.SiteNum = SiteNum
        self.ReciproticalVec = 2*pi*LA.inv(self.LatticeVec.transpose())
        if(SiteCoord == None):
            SiteCoord =[np.zeros((dim)) for i in range(self.SiteNum)]
        self.SiteCoord = SiteCoord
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

    def get_bulk_Hamiltonian_dense(self,k):
        return self.get_bulk_Hamiltonian(k).todense()
    
    def get_bulk_Hamiltonian(self,k):
        # get bulk Hamiltonian, dense matrix
        # k in lattice vector coordinates
        I = []
        J = []
        V = []
        for Item in self.InCell:
            Source = Item[0]
            Dest = Item[1]
            I.append(Item[1])
            J.append(Item[0])
            PhaseShift = 1
            for i in range(self.dim):
                PhaseShift *= exp(-2*pi*1j*(self.SiteCoord[Dest][i] - self.SiteCoord[Source][i])*k[i])
            V.append(Item[2]*PhaseShift)
        for Item in self.InterCell:
            Source = Item[0]
            Dest = Item[1]
            # print(Item)
            CellIndex = np.array(Item[3])
            # Forward = Item[4]
            PhaseShift = 1
            # phase = exp(-ikr) = exp(-i(k1*b1 + k2*b2 + k3*b3)(u*a1 + v*a2 + w*a3))
            #       = exp(-2*pi*i(k1*u + k2*v + k3*w))
            for i in range(self.dim):
                PhaseShift *= exp(-2*pi*1j*((CellIndex[i]
                                             + self.SiteCoord[Dest][i]
                                             - self.SiteCoord[Source][i])*k[i]))
            # if(not Forward):
            #     PhaseShift = PhaseShift.conjugate()
            I.append(Item[1])
            J.append(Item[0])
            V.append(Item[2]*PhaseShift)
        I_arr = np.array(I,dtype=int)
        J_arr = np.array(J,dtype=int)
        V_arr = np.array(V,dtype=np.complex)
        H_sparseMat = sparse.coo_matrix((V_arr,(I_arr,J_arr)),shape=(self.SiteNum,self.SiteNum))
        # return H_sparseMat.todense()
        return H_sparseMat