import numpy as np
import os
import datetime
from numbers import Number
from scipy import linalg as LA

np.set_printoptions(precision=4,suppress=True)

def DefauleName(params,band:int):
    namestr = '%.2f'%(params[0])
    for p in params[1:]:
        namestr += '_%.2f'%(p)
    namestr += '_%d'%(band)
    return namestr

class BerrySolver:
    name: str
    dim: int
    speed: bool
    modelpath: str
    def __init__(self,
                 EigenSolver,       # EigenSolver type
                 modelname:str,     # name of the model
                EigenVecName=DefauleName,  # name of eigen vectors
                 modelpath: str = None,
                 no_time: bool = False,
                 ):
        # Create model path
        if(modelpath == None):
            p = os.getcwd()
        else:
            p = modelpath
        # make directory
        self.name = modelname
        curr_time = datetime.datetime.now()
        timestr = curr_time.strftime('%Y-%m-%d_%H-%M')
        if(no_time):
            self.modelpath = p + '/' + self.name
        else:
            self.modelpath = p + '/' + self.name + timestr
        # if (not os.path.exists(self.modelpath)):
        #     os.mkdir(self.modelpath)

        # set solvers
        self.EigenSolver = EigenSolver
        self.speed = EigenSolver.speed
        self.dim = EigenSolver.dim
        self.EigenVecName = EigenVecName
        self.EigenSolver.filename = self.EigenVecName
        self.EigenSolver.save_func = lambda fname,X:self.SaveCsv(X,fname)


    def InnerProd(self,params1,band1,params2,band2):
        if(self.speed): # fast solvers
            EigenSys1 = self.EigenSolver.run(params1)
            EigenSys2 = self.EigenSolver.run(params2)
            LEigVs1 = EigenSys1[0]
            REigVs2 = EigenSys2[1]
            CwiseProd = LEigVs1[:,band1].conj()*REigVs2[:,band2]
            return CwiseProd.sum()
        else:           # slow solvers
            Filename1 = self.modelpath + '/' + self.EigenVecName(params1,band1)
            Filename2 = self.modelpath + '/' + self.EigenVecName(params2,band2)
            # print(Filename1 + 'LEigV.csv')
            if(not os.path.exists(Filename1 + 'LEigV.csv')):
                self.EigenSolver.run(params1, [band1,band2],save= True)
            if(not os.path.exists(Filename2 + 'REigV.csv')):
                self.EigenSolver.run(params2, [band1,band2],save= True)
            LEigv1 = np.loadtxt(Filename1 + 'LEigV.csv',dtype=np.complex,delimiter=',')
            REigv2 = np.loadtxt(Filename2 + 'REigV.csv',dtype=np.complex,delimiter=',')
            CwiseProd = LEigv1.conj()*REigv2
            return CwiseProd.sum()

    def loop(self,path:np.ndarray,bands:np.ndarray,RiemannSurface = None,saveloop = True):
        # Calculate Berry phase around the loop
        shape = path.shape
        N = shape[1]        # total number of parameters

        # type cast
        if (isinstance(bands, Number)):
            bands = [bands]

        if(saveloop):
            dir_index = self.SaveCsv(path,"ParamPath.csv",dirname='Parallel',auto_index=True)
            self.SaveCsv(bands, "Bands.csv", dirname='Parallel%d'%(dir_index))
            # # make directory to save the parallel eigenvectors
            # p = self.modelpath
            # i = 0
            # while(os.path.exists('%s/Parallel%d'%(p,i))):
            #     i += 1
            # currp = '%s/Parallel%d'%(p,i)
            # os.mkdir(currp)
            #
            # # Save the loop parameters
            # np.savetxt('%s/ParamPath.csv'%(currp),path,delimiter=',')
            # np.savetxt('%s/Bands.csv'%(currp),bands,delimiter=',')

        if(bands.__len__()==1):
        # Single band
            if(self.speed): # fast
                # Riemann surface for non-Hermitian Hamiltonian
                if(RiemannSurface == None):
                    RiemannSurface = bands
                LoopLevel = 0
                ExpBerry = 0
                ul_0, ur_0, Eigv = self.EigenSolver.run(path[:, 0], bands)
                ul_curr = ul_0
                ur_curr = ur_0
                while (ExpBerry.__abs__() < 0.5):
                    for i in range(0,N):
                        if(i == N):
                            ul_next,ur_next,Eigv = self.EigenSolver.run(path[:,0],RiemannSurface)
                        else:
                            ul_next,ur_next,Eigv = self.EigenSolver.run(path[:,i],RiemannSurface)
                        M = np.matmul(ul_curr.transpose().conj(),ur_next)
                        NextBand = M.__abs__().argmax()
                        phase = M[0,NextBand]/M.__abs__()[0,NextBand]
                        ur_curr = ur_next[:,NextBand]*np.conj(phase)
                        ul_curr = ul_next[:,NextBand]*np.conj(phase)
                        ur_curr = ur_curr.reshape((-1,1))
                        ul_curr = ul_curr.reshape((-1,1))
                        if(i == 0):
                            LEigenVecs = ul_curr
                            REigenVecs = ur_curr
                        else:
                            LEigenVecs = np.hstack([LEigenVecs,ul_curr])
                            REigenVecs = np.hstack([REigenVecs,ur_curr])
                    if(saveloop):
                        self.SaveCsv(LEigenVecs,"LeftEigenVecs_Loop%d"%(LoopLevel),dirname='Parallel%d'%(dir_index))
                        self.SaveCsv(REigenVecs,"RightEigenVecs_Loop%d"%(LoopLevel),dirname='Parallel%d'%(dir_index))
                        # np.savetxt("%s/LeftEigenVecs_Loop%d.csv"%(currp,LoopLevel),LEigenVecs,delimiter=',')
                        # np.savetxt("%s/RightEigenVecs_Loop%d.csv"%(currp,LoopLevel),REigenVecs,delimiter=',')
                    ExpBerry = np.dot(ul_curr.transpose().conj(),ur_0)
                    # Prepare for new loop
                    LoopLevel += 1
                return -np.imag(np.log(ExpBerry))/LoopLevel
            else:   # slow
                # slow solver is not supported
                print("Slow solver is not supported yet!")
                return 0

        # Multi bands: not supported
        else:
            print("Multi-band Berry phase is not supported yet!")
            return 0
            # # For fast solvers, eigenstates are saved as column vectors in one csv file
            # if(self.speed):
            #     ul_curr,ur_curr,Eigv = self.EigenSolver.run(path[:,0],bands)
            #     LEigenVecs = [ul_curr]
            #     REigenVecs = [ur_curr]
            #     for i in range(1,N):
            #         # print(path[:,i])
            #         ul_next,ur_next,Eigv = self.EigenSolver.run(path[:,i],bands)
            #         M = np.dot(ul_curr.conj().transpose(),ur_next)
            #         U,Q = LA.polar(M,side= 'left')
            #         ul_curr = np.dot(ul_next,U.transpose().conj())
            #         ur_curr = np.dot(ur_next,U.transpose().conj())
            #         LEigenVecs.append(ul_curr)
            #         REigenVecs.append(ur_curr)
            #     for i in range(bands.__len__()):
            #         b = int(bands[i])
            #         VecL = LEigenVecs[0][:,i].reshape((-1,1))
            #         VecR = REigenVecs[0][:,i].reshape((-1,1))
            #         for j in range(1,N):
            #             VecL = np.hstack([VecL,LEigenVecs[j][:,i].reshape((-1,1))])
            #             VecR = np.hstack([VecR,REigenVecs[j][:,i].reshape((-1,1))])
            #         np.savetxt("%s/band%d.csv"%(currp,b),VecL,delimiter=',')
            #         np.savetxt("%s/band%d.csv"%(currp,b),VecR,delimiter=',')
            #     ul_curr = LEigenVecs[-1]
            #     ur_next = REigenVecs[0]
            #     M = np.dot(ul_curr.transpose().conj(),ur_next)
            #     return M
            #
            # # For slow solvers, each eigenstate is saved in an independent file
            # else:
            #     pass

    def BerryLoop(self,path:np.ndarray,bands:np.ndarray,RiemannSurface = None,saveloop:bool = False):
        # Direct calculation of Berry phase around the loop
        shape = path.shape
        N = shape[1]  # total number of parameters

        # type cast
        if (isinstance(bands, Number)):
            bands = [bands]

        if (RiemannSurface == None):
            RiemannSurface = bands

        if(bands.__len__() == 1):
            # Single bands
            LoopLevel = 0
            currband = bands[0]
            while(LoopLevel == 0 or currband != bands[0]):
                ExpPhase = np.zeros((N),dtype=np.complex)
                for i in range(N):
                    if(i == N-1):
                        U = np.array([self.InnerProd(path[:, i], currband, path[:, 0], b) for b in RiemannSurface])
                    else:
                        U = np.array([self.InnerProd(path[:,i],currband,path[:,i+1],b) for b in RiemannSurface])
                    if(all(U.__abs__()<0.5)):
                        print("Warning: no match branch in the Riemann Surface! Maximal value: %.3f"%(U.__abs__().max()))
                    newindex = U.__abs__().argmax()
                    newband = RiemannSurface[newindex]
                    if(currband != newband):
                        print("Changed at i = %d! From %d to %d."%(i,currband,newband))
                    currband = newband
                    ExpPhase[i] = U[newindex]/abs(U[newindex])
                if(LoopLevel == 0):
                    All_ExpPhase = ExpPhase
                else:
                    All_ExpPhase = np.hstack([All_ExpPhase,ExpPhase])
                LoopLevel += 1
                if(LoopLevel>10):
                    print("Warning: loop level is over 10.")
                    return -np.imag(np.log(np.prod(All_ExpPhase)))/LoopLevel
            if(saveloop):
                return -np.imag(np.log(np.cumprod(All_ExpPhase))),LoopLevel
            else:
                return -np.imag(np.log(np.prod(All_ExpPhase)))/LoopLevel
        else:
            if (bands == RiemannSurface):
                ExpPhase = np.zeros((N), dtype=np.complex)
                m = bands.__len__()
                U = np.zeros((m,m))
                for i in range(N):
                    # Assemble link variable matrix
                    for j in range(m):
                        for k in range(m):
                            if(i == N): # Last one
                                U[j, k] = self.InnerProd(params1=path[:, i], band1=bands[j],
                                                         params2=path[:, 0], band2=bands[k])
                            else:
                                U[j,k] = self.InnerProd(params1=path[:,i],band1=bands[j],
                                                        params2=path[:,i+1],band2=bands[k])
                    # Calculate Berry phase
                    ExpPhase[i] = LA.det(U)/np.abs(LA.det(U))
                if (saveloop):
                    return -np.imag(np.log(np.cumprod(ExpPhase)))
                else:
                    return -np.imag(np.log(np.prod(ExpPhase)))
            else:
                print("Multi-band Riemann surface is not supported yet")
                return 0

    def Curvature(self,MeshGrids:np.ndarray,band,RiemannSurface = None):
        # type cast
        if (isinstance(band, Number)):
            band = [band]

        # calculate Berry curvature on the meshgrid
        if(RiemannSurface == None):
            RiemannSurface = band
        # meshgrids: (Dim, X, Y)
        Nd,Nx,Ny = MeshGrids.shape
        if(Nd != self.dim):
            print("Error! Parametric dimension does not match.")
            return 0

        ParamsPath = np.zeros((self.dim,5))
        BerryFlux = np.zeros((Nx-1,Ny-1))
        Area = np.zeros((Nx-1,Ny-1))
        for mx in range(Nx-1):
            for my in range(Ny-1):
                ParamsPath[:,0] = MeshGrids[:,  mx,     my]
                ParamsPath[:,1] = MeshGrids[:,  mx + 1, my]
                ParamsPath[:,2] = MeshGrids[:,  mx + 1, my + 1]
                ParamsPath[:,3] = MeshGrids[:,  mx,     my + 1]
                ParamsPath[:,4] = MeshGrids[:,  mx,     my]
                # calculate area
                MeshVec1 = MeshGrids[:, mx + 1, my] - MeshGrids[:, mx, my]
                MeshVec2 = MeshGrids[:, mx, my + 1] - MeshGrids[:, mx, my]
                G = np.mat([[np.dot(MeshVec1,MeshVec1),np.dot(MeshVec1,MeshVec2)],
                            [np.dot(MeshVec2,MeshVec1),np.dot(MeshVec2,MeshVec2)]])
                Area[mx,my] = np.sqrt(LA.det(G))
                BerryFlux[mx,my] = self.BerryLoop(ParamsPath,band,saveloop=False,RiemannSurface=RiemannSurface)
        return (BerryFlux,Area)

    def SaveCsv(self,data:np.ndarray,filename: str, dirname='',auto_index=False):
        # Save csv files
        if(not os.path.exists(self.modelpath)):
            os.mkdir(self.modelpath)
        if(type(dirname) == type('')):
            dirname = [dirname]

        currdir = self.modelpath
        for d in dirname[:-1]:
            if(d == ''):
                currdir = self.modelpath
                break
            currdir += '/' + d
            if(not os.path.exists(currdir)):
                os.mkdir(currdir)
        lastdirname = dirname[-1]
        if (auto_index):
            i = 0
            currdir_index = currdir + "/%s%d" % (lastdirname, i)
            while (os.path.exists(currdir_index)):
                i += 1
                currdir_index = currdir + "/%s%d" % (lastdirname, i)
            os.mkdir(currdir_index)
            np.savetxt(currdir_index + '/' + filename, data, delimiter=',')
            return i
        else:
            currdir += '/' + lastdirname
            if (not os.path.exists(currdir)):
                os.mkdir(currdir)
            np.savetxt(currdir + '/' + filename, data, delimiter=',')
