import sympy.matrices as symmat
from sympy import pi,I,exp,symbols



class TightBoundingModelSym:
    dim: int
    LatticeVec: symmat.Matrix  # In column vectors
    ReciproticalVec: symmat.Matrix # In column vectors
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
        self.LatticeVec = symmat.Matrix(LatticeVec)
        self.InCell = InCell
        self.InterCell = InterCell
        self.SiteNum = SiteNum
        self.ReciproticalVec = 2*pi*self.LatticeVec.inv().transpose()
        if(SiteCoord == None):
            SiteCoord =[[0 for j in range(dim)] for i in range(self.SiteNum)]
        self.SiteCoord = SiteCoord
        if(self.dim != self.LatticeVec.shape[0]):
            print("Warning: dimension and number of lattice vectors does not match!")
            self.dim = self.LatticeVec.shape[0]

    def cart2lattice(self,cart:symmat.Matrix):
        return self.ReciproticalVec.transpose()/(2*pi)*cart

    def lattice2cart(self,lattice:symmat.Matrix):
        return self.LatticeVec*lattice

    def reciprocal2cart(self,reciprocal:symmat.Matrix):
        return self.ReciproticalVec*reciprocal

    def cart2reciprocal(self,cart:symmat.Matrix):
        return self.LatticeVec.transpose()/(2*pi)*cart

    def get_bulk_Hamiltonian(self):
        # get bulk Hamiltonian, dense matrix
        # k in lattice vector coordinates
        k = symbols('k_1:3')
        Hamiltonian = symmat.SparseMatrix(self.SiteNum,self.SiteNum,
                                          {})
        for Item in self.InCell:
            Source = Item[0]
            Dest = Item[1]
            PhaseShift = 1
            for i in range(self.dim):
                # print(self.SiteCoord[Dest])
                # print(self.SiteCoord[Source])
                # print(k)
                # print(Source,Dest,i)
                PhaseShift *= exp(-2*pi*I*(self.SiteCoord[Dest][i] - self.SiteCoord[Source][i])*k[i])
            Hamiltonian += symmat.SparseMatrix(self.SiteNum,self.SiteNum,
                                               {(Item[1],Item[0]):(Item[2]*PhaseShift)})
        for Item in self.InterCell:
            Source = Item[0]
            Dest = Item[1]
            # print(Item)
            CellIndex = Item[3]
            # Forward = Item[4]
            PhaseShift = 1
            # phase = exp(-ikr) = exp(-i(k1*b1 + k2*b2 + k3*b3)(u*a1 + v*a2 + w*a3))
            #       = exp(-2*pi*i(k1*u + k2*v + k3*w))
            for i in range(self.dim):
                PhaseShift *= exp(-2*pi*I*((CellIndex[i]
                                             + self.SiteCoord[Dest][i]
                                             - self.SiteCoord[Source][i])*k[i]))
            Hamiltonian += symmat.SparseMatrix(self.SiteNum,self.SiteNum,
                                               {(Item[1],Item[0]):Item[2]*PhaseShift})
        return Hamiltonian