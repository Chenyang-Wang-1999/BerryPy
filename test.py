import numpy as np
import matplotlib.pyplot as plt
import BerrySolver as BS
from MatrixSolver import MatrixSolver
from math import pi,sqrt,sin,cos

def H_electron_in_B(params):
    sigmax = np.array([[0, 1], [1, 0]])
    sigmay = np.array([[0, -1j], [1j, 0]])
    sigmaz = np.array([[1, 0], [0, -1]])
    return params[0] * sigmax + params[1] * sigmay + params[2] * sigmaz

def MaScience17(params):
    deltaf = params[0]
    deltaA = params[1]
    deltag = params[2]
    deltaB = params[3]
    Xi = deltaf + 1j*deltaA
    Lambda = deltag + 1j*deltaB
    return np.array([[sqrt(2)*1j*(1+Lambda) ,-1, 0],
                     [-1,   1j*Xi,   -1],
                     [0,   -1,   -sqrt(2)*1j*(1+Lambda)]])

def SSH(k,v,w):
    return np.array([[0, v+w*np.exp(-1j*k[0])],
                     [v+w*np.exp(1j*k[0]),0]])

def MyName(params,bands):
    name = ''
    for i in range(3):
        name += 'h%d_%.3f_'%(i,params[i])
    name += 'band_%d'%(bands)
    return name

if __name__ == '__main__':
# electron in magnetic field: H = - B.s

    # MS = MatrixSolver(H_electron_in_B,True,3,True)
    # LEigVs,REigVs,EigVals = MS.run([1,0,0])
    # print(LEigVs)
    # print(REigVs)
    # print(EigVals)
    # print(np.dot(LEigVs.transpose().conj(),REigVs))

    # MS = MatrixSolver(H_electron_in_B,True, 3, True)
    # MS.filename = MyName
    # # MS.run([1, 0, 0],save=True)
    # MySolver = BS.BerrySolver(MS, 'Electron_in_magnetic', MyName, './test')
    # N = 50
    # Params = np.zeros((3,N))
    # v = 0.5
    # w = 1
    # Params[0,:] = v + w*np.cos(np.linspace(-pi,pi,N))
    # Params[1,:] = w*np.sin(np.linspace(-pi,pi,N))
    # b = MySolver.loop(Params,[0])
    # print(b)
    # Nx = 40
    # Ny = 40
    # theta = np.linspace(pi / 100, pi * 99 / 100, Nx)
    # phi = np.linspace(-pi, pi, Ny)
    # Phi, Theta = np.meshgrid(phi, theta)
    # ParamGrid = np.zeros((3, Nx, Ny))
    # ParamGrid[0, :, :] = np.sin(Theta) * np.cos(Phi)
    # ParamGrid[1, :, :] = np.sin(Theta) * np.sin(Phi)
    # ParamGrid[2, :, :] = np.cos(Theta)
    # Berry,Area = MySolver.Curvature(ParamGrid, [1])
    # plt.pcolor(Theta/pi,Phi/pi,Berry)
    # plt.xlabel(r'$\theta (\pi)$')
    # plt.ylabel(r'$\phi (\pi)$')
    # plt.show()
    # print(Berry.sum() / (2 * pi))

# Ma Guancong 2017 Science
    N = 200
    ms = MatrixSolver(MaScience17,True,4)
    MaSolver = BS.BerrySolver(ms,'Ma17Science',MyName,'./test')
    deltaA_array = np.hstack([np.linspace(-0.5,0.5,N),
                              np.ones(N),
                              np.linspace(0.5,-0.5,N),
                              -np.ones(N)])
    deltaf_array = np.hstack([np.ones(N),
                              np.linspace(0.5,-0.5,N),
                              -np.ones(N),
                              np.linspace(-0.5,0.5,N)])
    Params = np.vstack([np.zeros_like(deltaf_array),
                        np.zeros_like(deltaA_array),
                        deltaf_array,
                        deltaA_array])
    berry = MaSolver.loop(Params,1,RiemannSurface=[0,1,2],saveloop=True)
    berry2 = MaSolver.loop(Params, 0, RiemannSurface=[0, 1, 2], saveloop=True)
    berry3 = MaSolver.loop(Params, 2, RiemannSurface=[0, 1, 2], saveloop=True)
    print(berry)

# SSH model
#     N = 50
#     k = np.linspace(-pi,pi,N)
#     k = k.reshape((1,-1))
#     v = 0.5
#     w = 1
#     matrixfun = lambda k: SSH(k,v,w)
#     ms = MatrixSolver(matrixfun,True,1)
#     bs = BS.BerrySolver(ms,"SSH",MyName,"./test")
#     b = bs.loop(k,[0])
#     print(b)