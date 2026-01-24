from BerryPy.TightBinding import TightBindingModel
import numpy as np
import os

def SSH(u,v,gamma):
    dim = 1
    SiteNum = 2
    LatticeVec = [[1]]
    InCell = [[0,1,u],
              [1,0,u]]
    InterCell = [[1,0,v+gamma/2,(1,)],
                 [0,1,v-gamma/2,(-1,)]]
    return TightBindingModel(dim,SiteNum,LatticeVec,InCell,InterCell)

def namestr(u,v,gamma):
    return "SSH_u%.3f_v%.3f_gamma%.3f"%(u,v,gamma)

ParamList = [(1,0.5,g) for g in np.linspace(0,-0.9,10)]

directory = './test/'
filename = open("%sfilename.txt"%(directory),'w')
print("extension=.txt",file=filename)
for param in ParamList:
    tb = SSH(param[0],param[1],param[2])
    name = namestr(param[0],param[1],param[2])
    print(name,file=filename)
    tb.save_to_file('%s%s.txt'%(directory,name))
filename.close()

# os.system("python3 GBZ_calculation_from_file.py --Nprocess=2 --Nphi=50 --dir=test/")
# os.system("./dist/GBZ_calculation_from_file --Nprocess=2 --Nphi=50 --dir=test/")