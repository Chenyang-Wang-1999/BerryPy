import shutil
import os
from BerryPy import WITHOUT_BINARY,exec_path,site_packages

# if(not WITHOUT_BINARY):
#     os.remove("%s/GBZ_calculation_from_file"%(exec_path))
shutil.rmtree("%s/BerryPy"%(site_packages))