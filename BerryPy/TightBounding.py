import numpy as np
from math import sin,cos,sqrt,pi
from cmath import exp,log
import scipy.linalg as LA
import scipy.sparse as sparse
import scipy.sparse.linalg as SPLA
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class TightBoundingModel:
    dim: int
    LatticeVec: np.ndarray  # In column vectors
    ReciproticalVec: np.ndarray # In column vectors
    InCell: list        # In cell coupling
    # In cell coupling format
    # [from No, to No, coupling strength]
    InterCell: list     # Inter cell coupling
    # Inter cell coupling strength
    # [from No, to No, coupling strength, cell index(u,v,w)]
    # Direction: from (0,0,0) to (u,v,w)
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
        if(type(SiteCoord) == type(None)):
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

    def get_bulk_Hamiltonian_dense(self,k,subcell_coord:bool = False):
        return self.get_bulk_Hamiltonian(k,subcell_coord).todense()
    
    def get_bulk_Hamiltonian(self,k,subcell_coord:bool = False):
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
            if(subcell_coord):
                for i in range(self.dim):
                    if(type(k[i]) == type(None)):
                        continue
                    else:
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
                if(type(k[i]) == type(None)):
                    if(CellIndex[i] == 0):
                        continue
                    else:
                        PhaseShift = 0
                        break
                if(subcell_coord):
                    PhaseShift *= exp(-2*pi*1j*((CellIndex[i]
                                                 + self.SiteCoord[Dest][i]
                                                 - self.SiteCoord[Source][i])*k[i]))
                else:
                    PhaseShift *= exp(-2*pi*1j*CellIndex[i]*k[i])
            I.append(Item[1])
            J.append(Item[0])
            V.append(Item[2]*PhaseShift)
        I_arr = np.array(I,dtype=int)
        J_arr = np.array(J,dtype=int)
        V_arr = np.array(V,dtype=np.complex)
        H_sparseMat = sparse.coo_matrix((V_arr,(I_arr,J_arr)),shape=(self.SiteNum,self.SiteNum))
        # return H_sparseMat.todense()
        return H_sparseMat

    def get_supercell(self,CoordList:list,NewLatticeVec):
        # Expand single cell to a super cell
        # - New lattice vectors should be expanded under
        #   the basis of the old lattice vectors
        N_Lattice = CoordList.__len__()

        # Number of sites
        SiteNum = self.SiteNum*N_Lattice

        # Coordinate of sites
        SiteCoord = []
        Center_Coord = np.array([0 for i in range(self.dim)],dtype=float)
        for Cell_index in range(N_Lattice):
            if(CoordList[Cell_index].__len__() != self.dim):
                raise ValueError("Error! Dimension does not match! In coordinate list No. %d"%(Cell_index))
            for i in range(self.SiteNum):
                SiteCoord.append([self.SiteCoord[i][j] + CoordList[Cell_index][j] for j in range(self.dim)])
            for i in range(self.dim):
                Center_Coord[i] += CoordList[Cell_index][i]
        # print(Center_Coord)
        Center_Coord /= N_Lattice
        SiteCoord = np.dot(SiteCoord,LA.inv(NewLatticeVec).transpose())

        # Lattice vector
        NewLatticeVec = np.array(NewLatticeVec,dtype=int)
        LatticeVec = np.dot(self.LatticeVec,NewLatticeVec)

        # Count Interactions
        InCell = []
        InterCell = []

        for Cell_index in range(N_Lattice):
            for Incell_action in self.InCell:
                InCell.append([Incell_action[0] + self.SiteNum*Cell_index,
                               Incell_action[1] + self.SiteNum*Cell_index,
                               Incell_action[2]])
            for InterCell_action in self.InterCell:
                Current_Coord = np.array(CoordList[Cell_index],dtype=int)
                Next_Coord = Current_Coord + np.array(InterCell_action[3],dtype=int)
                Next_Coord_tuple = tuple(Next_Coord)
                if(CoordList.count(Next_Coord_tuple)):
                    Next_Cell_index = CoordList.index(Next_Coord_tuple)
                    InCell.append([InterCell_action[0] + self.SiteNum*Cell_index,
                                   InterCell_action[1] + self.SiteNum*Next_Cell_index,
                                   InterCell_action[2]])
                else:
                    CoordInNewLattice = np.dot(LA.inv(NewLatticeVec),Next_Coord-Center_Coord)
                    Nearest = np.array(np.round(CoordInNewLattice),dtype=int)
                    Next_Coord_shifted = Next_Coord - np.dot(NewLatticeVec,Nearest)
                    Next_Coord_tuple = tuple(Next_Coord_shifted)
                    if(CoordList.count(Next_Coord_tuple)):
                        Next_Cell_index = CoordList.index(Next_Coord_tuple)
                        InterCell.append([InterCell_action[0] + self.SiteNum*Cell_index,
                                          InterCell_action[1] + self.SiteNum*Next_Cell_index,
                                          InterCell_action[2],
                                          tuple(Nearest)])
                    else:
                        SuperCellCoordList = [Nearest + np.array([1,0],dtype=int),
                                          Nearest + np.array([-1,0],dtype=int),
                                          Nearest + np.array([0,1],dtype=int),
                                          Nearest + np.array([0,-1],dtype=int),
                                          Nearest + np.array([1,1],dtype=int),
                                          Nearest + np.array([1,-1],dtype=int),
                                          Nearest + np.array([-1,1],dtype=int),
                                          Nearest + np.array([-1,-1],dtype=int)]
                        Not_found = True
                        for SuperCellCoord in SuperCellCoordList:
                            Next_Coord_shifted = Next_Coord - np.dot(NewLatticeVec, SuperCellCoord)
                            Next_Coord_tuple = tuple(Next_Coord_shifted)
                            if(CoordList.count(Next_Coord_tuple)):
                                Next_Cell_index = CoordList.index(Next_Coord_tuple)
                                InterCell.append([InterCell_action[0] + self.SiteNum * Cell_index,
                                                  InterCell_action[1] + self.SiteNum * Next_Cell_index,
                                                  InterCell_action[2],
                                                  tuple(SuperCellCoord)])
                                Not_found = False
                                break
                        if(Not_found):
                            ErrorString = '(%d'%(Next_Coord[0])
                            for i in range(1,self.dim):
                                ErrorString += ',%d'%(Next_Coord[i])
                            ErrorString += ')'
                            raise ValueError("Not found lattice coordinate for sublattice %s"%(ErrorString))


        return TightBoundingModel(self.dim,
                                  SiteNum= SiteNum,
                                  LatticeVec=LatticeVec,
                                  InCell=InCell,
                                  InterCell=InterCell,
                                  SiteCoord = SiteCoord)

    def print_all_coordinates(self,filename:str = 'Coordinates.txt'):
        fp = open(filename,'w')
        print("In cell interaction:",file = fp)
        for item in self.InCell:
            print("Annihilation: %d, Creation: %d, Interaction: %.2f + %.2fi"\
                  %(item[0],item[1],item[2].real,item[2].imag),file=fp)
        print("Inter cell interaction:",file=fp)
        for item in self.InterCell:
            LatticeCoord = item[3]
            LatticeStr = '(%d'%(LatticeCoord[0])
            for i in range(1,self.dim):
                LatticeStr += ',%d'%(LatticeCoord[i])
            LatticeStr += ')'
            print("Annihilation: %d, Creation: %d, Interaction: %.2f + %.2fi, to lattice %s"\
                  %(item[0],item[1],item[2].real,item[2].imag,LatticeStr),file=fp)
        fp.close()
        
    def plot_lattice(self,Data = None, ShowCoupling = False, cmap = None):
        # plot 2D lattice or 3D lattice
        fig = plt.figure()
        Coords = [[self.SiteCoord[i][j] for i in range(self.SiteNum)] for j in range(self.dim)]
        Coords = self.lattice2cart(np.array(Coords))
        N_from = []
        N_to = []
        InnerText = []
        for item in self.InCell:
            if(item[0]!=item[1]):
                N_from.append(item[0])
                N_to.append(item[1])
                if(ShowCoupling):
                    if(item[2].type == complex):
                        InnerText.append("%.1f%+.1fi"%(item[2].real,item[2].imag))
                    else:
                        InnerText.append("%.1f"%(item[2]))
        InnerFromCoords = Coords[:,N_from]
        InnerDVec = Coords[:,N_to] - Coords[:,N_from]

        N_from = []
        N_to = []
        OuterText = []
        NextLatticeVec = np.zeros((self.dim,self.InterCell.__len__()),dtype=float)
        for i,item in enumerate(self.InterCell):
            NextCell = np.array(item[3])
            NextLatticeVec[:,i] = self.lattice2cart(NextCell)
            N_from.append(item[0])
            N_to.append(item[1])
            if(ShowCoupling):
                if (item[2].type == complex):
                    OuterText.append("%.1f%+.1fi" % (item[2].real, item[2].imag))
                else:
                    OuterText.append("%.1f" % (item[2]))
        OuterFromCoords = Coords[:,N_from]
        OuterDVec = (Coords[:,N_to] + NextLatticeVec - Coords[:,N_from])
        if(self.dim == 1):
            ax = fig.gca()
            if(type(Data) == type(None)):
                ax.scatter(Coords[0,:],np.zeros_like(Coords[0,:]),marker='o')
            else:
                sca = ax.scatter(Coords,np.zeros_like(Coords),s=200,marker='o',c = Data,cmap=cmap)
                plt.colorbar(sca)
            ax.quiver(InnerFromCoords[0,:], np.zeros_like(InnerFromCoords[0,:]),
                      InnerDVec[0,:],np.zeros_like(InnerDVec[0,:]),
                      scale=1, linewidth=0.1, angles='xy', scale_units='xy')
            if(ShowCoupling):
                ax.quiver(OuterFromCoords[0, :], np.zeros_like(OuterFromCoords[0, :]),
                          OuterDVec[0, :], np.zeros_like(OuterDVec[0, :]),
                          scale=1, linewidth=0.05, angles='xy', scale_units='xy')
            plt.axis('equal')
            return fig
        elif(self.dim == 2):
            ax = fig.gca()
            if(type(Data) == type(None)):
                ax.scatter(Coords[0,:],Coords[1,:],marker='o')
            else:
                sca = ax.scatter(Coords[0,:],Coords[1,:],s=200,marker='o',c=Data,cmap=cmap)
                plt.colorbar(sca)
            ax.quiver(InnerFromCoords[0,:],InnerFromCoords[1,:],
                      InnerDVec[0,:],InnerDVec[1,:],
                      scale=1, linewidth=0.1,color='k', angles='xy', scale_units='xy')
            if(ShowCoupling):
                ax.quiver(OuterFromCoords[0,:],OuterFromCoords[1,:],
                          OuterDVec[0,:],OuterDVec[1,:],
                          scale=1, linewidth=0.1,color='r', angles='xy', scale_units='xy')
            plt.axis('equal')
            return fig
        elif(self.dim == 3):
            raise Exception("Not support yet!")
        else:
            raise ValueError("Dimension error!")