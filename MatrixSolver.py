import numpy as np
from scipy import linalg as LA
import BerrySolver as BS
from math import pi,sin,cos,log,exp,sqrt
import matplotlib.pyplot as plt



class MatrixSolver:
    # Hamiltonian: function from parametric space to Hamiltonian 
    speed: bool             # Solver speed. For large matrix, speed = fast
    dim: int                # Dimension of parametric space
    def filename(self,params,band):
        return ''
    hermitian: bool
    tridiagonal: bool
    def __init__(self, Hamiltonian,speed,dim,hermitian:bool=False,
                 tridiagonal:bool=False):
        self.Hamiltonian = Hamiltonian
        self.speed = speed
        self.dim = dim
        self.hermitian = hermitian
        self.tridiagonal = tridiagonal      # not supported yet
    def run(self,params,bands= None,save:bool=False):
        H = self.Hamiltonian(params)
        H_shape = H.shape
        N = H_shape[1]
        if(bands == None):
            bands = range(N)
        if(self.hermitian):
            # Hermitian matrix eigenvalue
            EigVals,REigVs = LA.eigh(H)
            LEigVs = REigVs
        else:
            # Non-Hermitian matrix eigenvalue
            EigVals,LEigVs,REigVs = LA.eig(H,left=True,right=True,homogeneous_eigvals=False)

        # sort
        Sequence = np.argsort(EigVals.real)
        EigVals = EigVals[Sequence]
        LEigVs = LEigVs[:,Sequence]
        REigVs = REigVs[:,Sequence]

        # Normalization:
        # REigV^H * REigV = 1
        # LEigV^H * REigV = 1
        REigVProd = np.diag(np.dot(REigVs.transpose().conj(),REigVs))
        s = REigVProd.shape
        N = s[0]
        LREigVProd = np.diag(np.dot(LEigVs.transpose().conj(),REigVs))
        for i in range(N):
            REigVs[:,i] /= np.sqrt(REigVProd[i])
            LEigVs[:,i] /= LREigVProd[i].conj()

        # slow solver: save .csv files
        if(save):
            print('hhh')
            if(self.speed):
                print("Warning: Fast solver but save eigen vectors!")
            np.savetxt(self.filename(params, 0) + 'EigVal.csv', EigVals, delimiter=',')
            for b in bands:
                np.savetxt(self.filename(params,b) + 'LEigV.csv',LEigVs[:,b],delimiter=',')
                np.savetxt(self.filename(params,b) + 'REigV.csv',REigVs[:,b],delimiter=',')
        LEigVs_out = LEigVs[:,bands]
        REigVs_out = REigVs[:,bands]
        if(bands.__len__() == 1):
            LEigVs_out = LEigVs_out.reshape((-1,1))
            REigVs_out = REigVs_out.reshape((-1,1))
        return (LEigVs_out,REigVs_out,EigVals[bands])

if __name__ == '__main__':
# electron in magnetic field: H = - B.s
    def H_electron_in_B(params):
        sigmax = np.array([[0,1],[1,0]])
        sigmay = np.array([[0,-1j],[1j,0]])
        sigmaz = np.array([[1,0],[0,-1]])
        return params[0]*sigmax + params[1]*sigmay + params[2]*sigmaz
    # MS = MatrixSolver(H_electron_in_B,True,3,True)
    # LEigVs,REigVs,EigVals = MS.run([1,0,0])
    # print(LEigVs)
    # print(REigVs)
    # print(EigVals)
    # print(np.dot(LEigVs.transpose().conj(),REigVs))
    def MyName(params,bands):
        name = ''
        for i in range(3):
            name += 'h%d_%.3f_'%(i,params[i])
        name += 'band_%d'%(bands)
        return name
    MS = MatrixSolver(H_electron_in_B,True, 3, True)
    MS.filename = MyName
    # MS.run([1, 0, 0],save=True)
    MySolver = BS.BerrySolver(MS,'Electron_in_magnetic',MyName,'./test')
    Theta = np.linspace(0,pi,20)
    Phi = np.linspace(-pi,pi,10)
    Berry = np.zeros_like(Theta)
    Parameters = np.zeros((3,10))
    for i,theta in enumerate(Theta):
        Parameters[0,:] = np.sin(theta)*np.cos(Phi)
        Parameters[1,:] = np.sin(theta)*np.sin(Phi)
        Parameters[2,:] = np.cos(theta)
        Berry[i] = MySolver.loop(Parameters,[0],saveloop=False)
    plt.plot(Theta,Berry/pi)
    plt.show()

#