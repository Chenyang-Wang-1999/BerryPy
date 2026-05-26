# This file will setup BerryPy for your computer
# The package "BerryPy" will be sent to your local site-packages
# and the binary "GBZ_calculation_from_file" will be sent to the directory bin of your python
import sys
import os
import site
import shutil
import stat

# Use script location to resolve paths, so setup.py works from any CWD
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_BERRYPY = os.path.join(SCRIPT_DIR, "src", "BerryPy")

argv = []
for arg in sys.argv:
    if(arg[0] == '-'):
        argv.append(arg)

WITHOUT_BINARY = True   # Run-from-binary is not supported

try:
    import numpy
except:
    os.system("pip3 install numpy -i https://pypi.tuna.tsinghua.edu.cn/simple some-package")
    
try:
    import scipy
except:
    os.system("pip3 install scipy -i https://pypi.tuna.tsinghua.edu.cn/simple some-package")

try:
    import datetime
except:
    os.system("pip3 install datetime -i https://pypi.tuna.tsinghua.edu.cn/simple some-package")

fflags = open(os.path.join(SRC_BERRYPY, 'flags.py'), 'w')
try:
    import sympy
    print("HAVE_SYMPY = True",file=fflags)
except:
    print("HAVE_SYMPY = False",file=fflags)

try:
    import phcpy
    print("HAVE_PHCPY = True",file=fflags)
except:
    print("HAVE_PHCPY = False",file=fflags)

try:
    import meep
    print("HAVE_MEEP = True",file=fflags)
except:
    print("HAVE_MEEP = False",file=fflags)

print("version = '3.12 develop'",file=fflags)

if(sys.platform == 'linux'):
    exec_path = sys.exec_prefix + '/bin'
elif(sys.platform == 'win32' or sys.platform == 'win64'):
    exec_path = sys.exec_prefix

print("exec_path = r'%s'"%(exec_path), file=fflags)

site_packages = site.getusersitepackages()
# site_packages = site.getsitepackages()[0]
print("site_packages = r'%s'"%(site_packages),file=fflags)

print("WITHOUT_BINARY = ",WITHOUT_BINARY,file=fflags)

fflags.close()

print("BerryPy is installed to %s/BerryPy"%(site_packages))
shutil.copytree(SRC_BERRYPY, os.path.join(site_packages, "BerryPy"), dirs_exist_ok=True)
