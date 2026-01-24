from BerryPy.flags import *
import numpy as np
from math import sin,cos,sqrt,pi,log10
from cmath import exp,log
import scipy.linalg as LA
import scipy.sparse as sparse
import multiprocessing
from multiprocessing import freeze_support

if(HAVE_SYMPY):
    import sympy as sp
    # from sympy.polys.matrices import DomainMatrix
    from sympy.polys.polymatrix import PolyMatrix
    from BerryPy.charpoly_berkowitz import charpoly_berkowitz
if(HAVE_PHCPY):
    import phcpy.solver as phc

if(HAVE_SYMPY):
    def get_minimum_nonzero_pow(p:sp.Poly):
        all_terms = p.terms()
        return all_terms[-1][0][0]

from scipy import optimize


class ComplexEqConverter:
    def __init__(self, fun, cdim) -> None:
        self.fun = fun
        self.cdim = cdim

    def __call__(self, x_re, *args):
        x = x_re[:self.cdim] + 1j * x_re[self.cdim:]
        eq_LHS, eq_jac = self.fun(x, *args)

        # convert to real equation
        eq_LHS_re = np.zeros(2*self.cdim)
        eq_LHS_re[:self.cdim] = eq_LHS.real
        eq_LHS_re[self.cdim:] = eq_LHS.imag

        eq_jac_re = np.zeros((2*self.cdim, 2*self.cdim))
        eq_jac_re[:self.cdim, :self.cdim] = eq_jac.real 
        eq_jac_re[:self.cdim, self.cdim:] = - eq_jac.imag
        eq_jac_re[self.cdim:, :self.cdim] = eq_jac.imag
        eq_jac_re[self.cdim:, self.cdim:] = eq_jac.real
        return eq_LHS_re, eq_jac_re


def complex_root(complex_fun, x0, **options):
    fun = ComplexEqConverter(complex_fun, len(x0))
    x0_re = np.zeros(2*fun.cdim)
    x0_re[:fun.cdim] = x0.real
    x0_re[fun.cdim:] = x0.imag
    res= optimize.root(fun, x0_re, **options)
    x_re = res.x
    # jac_re = res.jac
    res.x = x_re[:fun.cdim] + 1j * x_re[fun.cdim:]
    if('args' in options.keys()):
        val, jac = complex_fun(x0,*options['args'])
    else:
        val, jac = complex_fun(x0)
    res.jac = jac
    return res


def get_new_site_index(CurrCoord:tuple, CurrSiteIndex:int, SiteData:list,
                       NewLatticeVec:np.ndarray,CenterCoord:np.ndarray):
    # SiteData = [(Coord1,Site1),(Coord2,Site2),...]
    dim = CurrCoord.__len__()
    CurrSiteData = (CurrCoord, CurrSiteIndex)
    # If New site is in the same unit cell
    if (SiteData.count(CurrSiteData)):
        # The index of NewSiteData in the SiteData list is the Next site index
        NewCellIndex = SiteData.index(CurrSiteData)
        NewCoord = tuple([0 for i in range(dim)])
        return (NewCoord,NewCellIndex)
    else:
        CurrCoord_arr = np.array(CurrCoord,dtype=int)
        CoordInNewLattice = np.dot(LA.inv(NewLatticeVec), CurrCoord_arr - CenterCoord)
        Nearest = np.array(np.round(CoordInNewLattice), dtype=int)
        Curr_Coord_shifted = CurrCoord_arr - np.dot(NewLatticeVec, Nearest)
        Curr_Coord_shifted_tuple = tuple(Curr_Coord_shifted)
        if (SiteData.count((Curr_Coord_shifted_tuple,CurrSiteIndex))):
            NewCellIndex = SiteData.index((Curr_Coord_shifted_tuple,CurrSiteIndex))
            NewCoord = tuple(Nearest)
            return (NewCoord,NewCellIndex)
        else:
            SuperCellCoordList = [Nearest + np.array([1, 0], dtype=int),
                                  Nearest + np.array([-1, 0], dtype=int),
                                  Nearest + np.array([0, 1], dtype=int),
                                  Nearest + np.array([0, -1], dtype=int),
                                  Nearest + np.array([1, 1], dtype=int),
                                  Nearest + np.array([1, -1], dtype=int),
                                  Nearest + np.array([-1, 1], dtype=int),
                                  Nearest + np.array([-1, -1], dtype=int)]
            for SuperCellCoord in SuperCellCoordList:
                Next_Coord_shifted = CurrCoord_arr - np.dot(NewLatticeVec, SuperCellCoord)
                Next_Coord_tuple = tuple(Next_Coord_shifted)
                if (SiteData.count((Next_Coord_tuple,CurrSiteIndex))):
                    NewCellIndex = SiteData.index((Next_Coord_tuple,CurrSiteIndex))
                    NewCoord = tuple(SuperCellCoord)
                    return (NewCoord,NewCellIndex)

    ErrorString = '(%d' % (CurrCoord[0])
    for i in range(1, dim):
        ErrorString += ',%d' % (CurrCoord[i])
    ErrorString += ')'
    raise ValueError("Lattice coordinate for sublattice %s is not found" % (ErrorString))

def get_E_and_beta(params):
    phi_index = params[0]
    N_phi = params[1]
    beta = params[2]
    CharPoly = params[3]
    E_var = sp.symbols('x')
    M = params[4]

    E_list = []
    beta_list = []

    phi_list = np.linspace(0, pi, N_phi)
    phi = phi_list[phi_index]
    # creating process bar
    curr_percentage = round(phi_index * 80 / N_phi)
    print("#" * curr_percentage + '-' * (80 - curr_percentage))
    ##
    phase = exp(1j * phi)
    if (abs(phi) < 1e-6):
        AuxPoly = beta[0] * CharPoly.diff(beta[0])
    else:
        AuxPoly = CharPoly.subs(beta[0], phase * beta[0])
        AuxPoly = sp.Poly(AuxPoly.as_expr(), [E_var, beta[0]])
    CharStr = str(CharPoly.as_expr())
    AuxStr = str(AuxPoly.as_expr())
    CharStr = CharStr.replace('**', '^').replace('I', 'i') + ';'
    AuxStr = AuxStr.replace('**', '^').replace('I', 'i') + ';'
    if('NaN' in CharStr):
        print("NaN in CharStr:")
        print(CharStr)
        fp = open('err_charpoly_phi%.3fpi.txt'%(phi),'w')
        print(CharPoly.as_expr(),file=fp)
        fp.close()
        return 1
    if('NaN' in AuxStr):
        print("Nan in AuxStr:")
        print(AuxStr)
        fp = open('err_auxpoly_phi%.3fpi.txt'%(phi), 'w')
        print(AuxPoly.as_expr(), file=fp)
        fp.close()
        return 1
    PolySys = [CharStr, AuxStr]
    try:
        All_Sols = phc.solve(PolySys, dictionary_output=True)
    except SyntaxError:
        return 1

    jac_poly = [
        [CharPoly.diff(E_var), CharPoly.diff(beta[0])],
        [AuxPoly.diff(E_var), AuxPoly.diff(beta[0])]
    ]
    def local_aGBZ_fun(E_and_beta):
        ''' Evaluate [CharPoly, AuxPoly], and return the value and jacobian '''
        eval_dict = {
            E_var: E_and_beta[0],
            beta[0]: E_and_beta[1]
        }
        val = np.array(
            [CharPoly.eval(eval_dict),
             AuxPoly.eval(eval_dict)],
            dtype=complex
        )
        jac = np.zeros((2,2), dtype=complex)
        for row_ind in range(2):
            for col_ind in range(2):
                jac[row_ind, col_ind] = jac_poly[row_ind][col_ind].eval(eval_dict)

        return val, jac

    curr_Es = []
    for sol in All_Sols:
        curr_sol = np.array([sol['x'], sol[str(beta[0])]])
        res = complex_root(local_aGBZ_fun, curr_sol, jac=True)
        curr_Es.append(res['x'][0])
        ### DEBUG
        # print(sol)
        # print(res)
        # input()
        ### END DEBUG
    curr_Es = np.unique(curr_Es)
    for curr_E in curr_Es:
        # solve polynomial eq for certain E
        curr_charpoly = CharPoly.subs('x', curr_E).as_poly()
        curr_charpoly_list = [complex(s) for s in curr_charpoly.as_list()]
        all_roots = np.roots(curr_charpoly_list)
        # sort all solutions
        all_roots_abs = np.abs(all_roots)
        all_roots_arg = all_roots_abs.argsort()
        all_roots = all_roots[all_roots_arg]
        all_roots_abs = all_roots_abs[all_roots_arg]

        # assert: |beta_M| = |beta_{M+1}|. (all_roots_abs[M-1] == all_roots_abs[M] in the script)
        # if (abs(all_roots_abs[M - 1] - all_roots_abs[M]) < 1e-12):
        all_roots_diff = abs(all_roots_abs[1:] - all_roots_abs[0:-1])
        # diff_ref = all_roots_diff.mean()
        diff_ref = all_roots_abs[M]
        # print(diff_ref)
        if (all_roots_diff[M-1]<1e-3*diff_ref):
            # print(diff_ref)
            # print(all_roots_diff[M-1])
            # print(abs(all_roots_abs[M] - all_roots_abs[M-1]))
            if(abs(all_roots_abs[M] - all_roots_abs[M-1])>1e-8):
                print("Warning: Large error detected, error:1e%d"%(int(log10(abs(all_roots_abs[M] - all_roots_abs[M-1])))))
            # print('hhh')
            E_list.append(curr_E)
            beta_list.append(all_roots[M - 1])
            E_list.append(curr_E)
            beta_list.append(all_roots[M])
    return (np.array(E_list),np.array(beta_list))

if(HAVE_SYMPY):
    def sparse_eye(n:int):
        # return a sparse matrix of dimension n
        Elements = {}
        for j in range(n):
            Elements[(j,j)] = 1
        return sp.matrices.SparseMatrix(n,n,Elements)

class TightBindingModel:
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
    # Farthest intercell coupling
    FarthestCoupling: list
    def __init__(self,dim:int=1,SiteNum:int=1,LatticeVec=[[1]],InCell:list = [], InterCell:list = [],
                 SiteCoord = None):
        self.dim = dim
        self.LatticeVec = np.array(LatticeVec)
        self.InCell = InCell
        self.InterCell = InterCell
        self.SiteNum = SiteNum
        self.ReciproticalVec = self.get_reciprocal()
        if(type(SiteCoord) == type(None)):
            SiteCoord =[np.zeros((dim)) for i in range(self.SiteNum)]
        self.SiteCoord = SiteCoord
        LatticShape = self.LatticeVec.shape
        if(self.dim != LatticShape[1]):
            print("Warning: dimension and number of lattice vectors does not match!")
            self.dim = LatticShape[1]
        # Count farthest coupling
        self.FarthestCoupling = [0 for i in range(self.dim)]
        for coupling in self.InterCell:
            for i in range(self.dim):
                if self.FarthestCoupling[i] < abs(coupling[3][i]):
                    self.FarthestCoupling[i] = abs(coupling[3][i])

    def get_reciprocal(self):
        Ga = np.dot(self.LatticeVec.transpose(),self.LatticeVec)
        C =2*pi*LA.inv(Ga)
        return np.dot(self.LatticeVec,C)

    def cart2lattice(self,cart:np.ndarray):
        return np.dot(self.ReciproticalVec.transpose()/(2*pi),cart)

    def lattice2cart(self,lattice:np.ndarray):
        return np.dot(self.LatticeVec,lattice)

    def reciprocal2cart(self,reciprocal:np.ndarray):
        return np.dot(self.ReciproticalVec,reciprocal)

    def cart2reciprocal(self,cart:np.ndarray):
        return np.dot(self.LatticeVec.transpose()/(2*pi),cart)

    def get_bulk_Hamiltonian_dense(self,k,subcell_coord:bool = False):
        return self.get_bulk_Hamiltonian_old(k,subcell_coord).todense()
    
    def get_bulk_Hamiltonian(self, k):
        # TODO: subcell_coord
        # betaj = exp(2 pi i kj)
        beta = [np.exp(2.0j * np.pi * curr_k) for curr_k in k]
        return self.get_bulk_Hamiltonian_complex(beta)
    
    def get_bulk_Hamiltonian_old(self,k,subcell_coord:bool = False):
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
        V_arr = np.array(V,dtype=complex)
        H_sparseMat = sparse.coo_matrix((V_arr,(I_arr,J_arr)),shape=(self.SiteNum,self.SiteNum))
        # return H_sparseMat.todense()
        return H_sparseMat

    def get_bulk_Hamiltonian_complex(self, beta: list):
        ''' bulk Hamiltonian with complex translational factor 
            beta: list of betas
        '''

        I = []
        J = []
        V = []
        for Item in self.InCell:
            Source = Item[0]
            Dest = Item[1]
            I.append(Item[1])
            J.append(Item[0])
            V.append(Item[2])

        for Item in self.InterCell:
            CellIndex = np.array(Item[3])
            PhaseShift = 1
            # phase = exp(-ikr) = exp(-i(k1*b1 + k2*b2 + k3*b3)(u*a1 + v*a2 + w*a3))
            #       = exp(-2*pi*i(k1*u + k2*v + k3*w))
            # phase = beta1**u * beta2 ** v * beta3 ** w, 
            # betaj = exp(2 pi i kj)
            for i in range(self.dim):
                if(beta[i] is None):
                    if(CellIndex[i] == 0):
                        continue
                    else:
                        PhaseShift = 0
                        break
                PhaseShift *= beta[i] ** (-CellIndex[i])
            I.append(Item[1])
            J.append(Item[0])
            V.append(Item[2]*PhaseShift)
        I_arr = np.array(I,dtype=int)
        J_arr = np.array(J,dtype=int)
        V_arr = np.array(V,dtype=complex)
        H_sparseMat = sparse.coo_matrix((V_arr,(I_arr,J_arr)),shape=(self.SiteNum,self.SiteNum))
        return H_sparseMat

    def get_bulk_Hamiltonian_diff(self, beta: list, diff_orders: list):
        ''' Differentials of h(beta) 
            beta: list of betas
            diff_orders: orders of derivatives
        '''
        I = []
        J = []
        V = []
        if all([diff_order == 0 for diff_order in diff_orders]):
            for Item in self.InCell:
                Source = Item[0]
                Dest = Item[1]
                I.append(Item[1])
                J.append(Item[0])
                V.append(Item[2])

        for Item in self.InterCell:
            CellIndex = np.array(Item[3])
            PhaseShift = 1
            # phase = exp(-ikr) = exp(-i(k1*b1 + k2*b2 + k3*b3)(u*a1 + v*a2 + w*a3))
            #       = exp(-2*pi*i(k1*u + k2*v + k3*w))
            # phase = beta1**u * beta2 ** v * beta3 ** w, 
            # betaj = exp(2 pi i kj)
            for i in range(self.dim):
                if(beta[i] is None):
                    if(CellIndex[i] == 0):
                        continue
                    else:
                        PhaseShift = 0
                        break
                der_coeff = 1
                for der_order in range(diff_orders[i]):
                    der_coeff *= -CellIndex[i] - der_order
                PhaseShift *= der_coeff * (beta[i] ** (-CellIndex[i] - diff_orders[i]))
            I.append(Item[1])
            J.append(Item[0])
            V.append(Item[2]*PhaseShift)
        I_arr = np.array(I,dtype=int)
        J_arr = np.array(J,dtype=int)
        V_arr = np.array(V,dtype=complex)
        H_sparseMat = sparse.coo_matrix((V_arr,(I_arr,J_arr)),shape=(self.SiteNum,self.SiteNum))
        return H_sparseMat

    def locally_transform(self, V: np.ndarray, tol=1e-16):
        ''' psi_{old} = V psi_{new}'''
        site_num = self.SiteNum
        # intra-cell
        intra_cell = self.InCell
        intra_cell_mat = np.zeros((site_num, site_num), dtype=complex)
        for item in intra_cell:
            intra_cell_mat[item[1], item[0]] += item[2]
        new_intra_cell_mat = (LA.inv(V)) @ intra_cell_mat @ V
        new_intra_cell = []
        for mu in range((new_intra_cell_mat.shape[0])):
            for nu in range((new_intra_cell_mat.shape[1])):
                if(abs(new_intra_cell_mat[mu, nu]) > tol):
                    new_intra_cell.append(
                        [nu, mu, new_intra_cell_mat[mu, nu]]
                    )
        
        # inter-cell
        all_inter_cell_mat = {}
        inter_cell = self.InterCell
        for item in inter_cell:
            if(item[3] not in all_inter_cell_mat.keys()):
                all_inter_cell_mat[item[3]] = np.zeros((site_num, site_num), dtype=complex)
            all_inter_cell_mat[item[3]][item[1], item[0]] += item[2]
        
        new_inter_cell = []
        for curr_key in all_inter_cell_mat.keys():
            new_inter_cell_mat = (LA.inv(V)) @ all_inter_cell_mat[curr_key] @ V
            for mu in range((new_inter_cell_mat.shape[0])):
                for nu in range((new_inter_cell_mat.shape[1])):
                    if(abs(new_inter_cell_mat[mu, nu]) > tol):
                        new_inter_cell.append(
                            [nu, mu, new_inter_cell_mat[mu, nu], curr_key]
                        )
        return TightBindingModel(
            self.dim, self.SiteNum, self.LatticeVec, new_intra_cell, new_inter_cell, self.SiteCoord
        )

    def get_exponentially_scaled_system(self, r: list):
        ''' Scale the system by list r, and return new system 
            psi_old = r^j psi_new 
        '''
        dim = self.dim
        site_num = self.SiteNum
        lattice_vec = self.LatticeVec
        intra_cell = self.InCell
        old_inter_cell = self.InterCell
        site_coords = self.SiteCoord

        inter_cell = []
        for curr_term in old_inter_cell:
            curr_exponent = 1
            for curr_dim in  range(dim):
                curr_exponent *= r[curr_dim] ** (-curr_term[3][curr_dim])
            inter_cell.append(
                [curr_term[0], curr_term[1], curr_term[2] * curr_exponent, curr_term[3]]
            )
            
        return TightBindingModel(dim, site_num, lattice_vec, intra_cell, inter_cell, site_coords)

    def get_continuum_Hamiltonian(self):
        if(not HAVE_SYMPY):
            raise ModuleNotFoundError("Error! sympy package is not found. Continuum band calculaion requires sympy package")
        beta = sp.symbols('beta_1:%d'%(self.dim+1))
        Hamiltonian = sp.matrices.SparseMatrix(self.SiteNum, self.SiteNum,
                                          {})
        for Item in self.InCell:
            # No phase shift
            # PhaseShift = 1
            Hamiltonian += sp.matrices.SparseMatrix(self.SiteNum, self.SiteNum,
                                               {(Item[1], Item[0]): Item[2]})
        for Item in self.InterCell:
            CellIndex = Item[3]
            PhaseShift = 1
            # phase = beta_1^(-u1)*beta_2^(-u2)*beta_3^(-u3)...
            for i in range(self.dim):
                # Eliminate the negative powers by multiplying farthest coupling
                PhaseShift *= beta[i]**(- CellIndex[i])
            Hamiltonian += sp.matrices.SparseMatrix(self.SiteNum, self.SiteNum,
                                               {(Item[1], Item[0]): Item[2] * PhaseShift})
        return Hamiltonian

    def get_characteristic_polynomial(self,N_process = 1):
        if(not HAVE_SYMPY):
            raise ModuleNotFoundError(
                "Error! sympy package is not found. Continuum band calculaion requires sympy package")
        # get characteristic polynomial of continuum Hamiltonian
        # E = sp.symbols('E')
        # CharMat = E*sp.eye(self.SiteNum) - self.get_continuum_Hamiltonian()
        # CharPoly = CharMat.det(method='berkowitz')
        beta = sp.symbols('beta_1:%d' % (self.dim + 1))
        E = sp.symbols('E')
        Hamiltonian = self.get_continuum_Hamiltonian()
        CharMat = Hamiltonian
        MultipliedE = E
        for j in range(self.dim):
            CharMat *= beta[j]**self.FarthestCoupling[j]
            MultipliedE *= beta[j]**self.FarthestCoupling[j]
        # CharMat_poly = CharMat.applyfunc(lambda elem:sp.Poly(elem,[E]+list(beta),domain=sp.CC).as_expr())
        # CharMat_poly = CharMat.applyfunc(lambda elem:sp.Poly(elem,[E]+list(beta),domain=sp.CC))
        # CharMat_poly = CharMat.expand(power_base = [E]+list(beta))
        # CharMat_poly = PolyMatrix(CharMat.applyfunc(lambda elem:sp.Poly(elem,[E]+list(beta),domain=sp.CC)).tolist())
        # CharMat_poly = PolyMatrix(CharMat.applyfunc(lambda elem:sp.Poly(elem,[E]+list(beta),domain=sp.CC)))
        # print(CharMat_poly)
        # CharMat_poly =

        lam = sp.Symbol('lambda')
        CharPoly_beta = charpoly_berkowitz(CharMat,lam,
                                           beta,
                                           N_process=N_process)
        CharPoly = sp.Poly.from_poly(CharPoly_beta.replace(lam,MultipliedE),[E]+list(beta),domain = sp.CC)

        for j in range(self.dim):
            CharPoly *= beta[j]**(-self.SiteNum*self.FarthestCoupling[j])
        return CharPoly

    def get_characteristic_polynomial_data(self):
        if(not HAVE_SYMPY):
            raise ModuleNotFoundError(
                "Error! sympy package is not found. Continuum band calculaion requires sympy package")
        beta = sp.symbols('beta_1:%d' % (self.dim + 1))
        E = sp.symbols('E')
        Hamiltonian = self.get_continuum_Hamiltonian()
        CharMat = Hamiltonian
        MultipliedE = E
        for j in range(self.dim):
            CharMat *= beta[j]**self.FarthestCoupling[j]
            MultipliedE *= beta[j]**self.FarthestCoupling[j]
        
        lam = sp.Symbol('lambda')
        CharPoly_beta = charpoly_berkowitz(CharMat,lam,
                                           beta)
        CharPoly = sp.Poly.from_poly(CharPoly_beta.replace(lam,MultipliedE),[E]+list(beta),domain = sp.CC)

        coeffs = CharPoly.coeffs()
        degs = np.array(CharPoly.monoms(),dtype=int)
        
        for j in range(self.dim):
            degs[:,j+1] -= self.SiteNum*self.FarthestCoupling[j]
        return coeffs, degs

    def get_GBZ(self, N_phi:int = 50,N_process = 1):
        '''
            get_GBZ(N_phi:int = 50, N_process = 1) -> (E, beta)
        '''
        # check HAVE_PHCPY
        if(not HAVE_PHCPY):
            raise ModuleNotFoundError("Error! phcpy is not found!")
        if (not HAVE_SYMPY):
            raise ModuleNotFoundError(
                "Error! sympy package is not found. Continuum band calculaion requires sympy package")

        # get characteristic polynomial
        beta = sp.symbols('beta_1:%d' % (self.dim + 1))
        CharPoly = self.get_characteristic_polynomial()
        # Eliminate minus powers
        Max_M_alldim = [self.SiteNum*fc for fc in self.FarthestCoupling] # Maximum minus power
        for i in range(self.dim):
            NewCharPoly = CharPoly * beta[i]**Max_M_alldim[i]

        # find extra poly
        M_alldim = [0 for fc in self.FarthestCoupling]
        for i in range(self.dim):
            ExtraDim = get_minimum_nonzero_pow(sp.Poly(NewCharPoly,beta[i]))
            M_alldim[i] = Max_M_alldim[i] - ExtraDim
            print("For dimension %d, extra power = %d"%(i,ExtraDim))

        for i in range(self.dim):
            CharPoly *= beta[i]**M_alldim[i]

        CharPoly = sp.Poly(CharPoly,domain=sp.CC)
        CharPoly = CharPoly.subs(sp.symbols('E'),sp.symbols('x'))

        # TODO: Multi-dimensional GBZ
        if(self.dim != 1):
            raise ValueError("Multi-dimensional GBZ is not supported yet")

        # one-dimensional GBZ
        E_list = []
        beta_list = []
        M = M_alldim[0]

        params = [(phi_index,N_phi,beta,CharPoly,M) for phi_index in range(N_phi)]

        if(N_process == 1):
            Results = [get_E_and_beta(p) for p in params]
        else:
            pool = multiprocessing.Pool(processes=N_process)
            Results = pool.map(get_E_and_beta, params)

        if(1 in Results):
            err_pos = Results.index(1)
            E_list = []
            beta_list = []
            for curr_elem in Results:
                if(curr_elem != 1):
                    E_list.append(curr_elem[0])
                    beta_list.append(curr_elem[1])
            return (1,err_pos,CharPoly, np.hstack(E_list), np.hstack(beta_list))

        E_list = [tup[0] for tup in Results]
        beta_list = [tup[1] for tup in Results]

        return (0, np.hstack(E_list),np.hstack(beta_list))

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
                            raise ValueError("Lattice coordinate for sublattice %s is not found"%(ErrorString))


        return TightBindingModel(self.dim,
                                 SiteNum= SiteNum,
                                 LatticeVec=LatticeVec,
                                 InCell=InCell,
                                 InterCell=InterCell,
                                 SiteCoord = SiteCoord)

    def get_supercell_and_eliminate(self,CoordList:list,NewLatticeVec,eliminate:list=[]):
        '''
        Expand single cell to a super cell, and eliminate the sites defined by "eliminate"

        Example: 
            rect_coord = [(1,-1), (0,0), (0,1)]
            rect_lattice_vec = np.array(
                [[1, -1], 
                [0, 2]]
            )
            h_rect = h0.get_supercell_and_eliminate(CoordList=rect_coord,
                                                NewLatticeVec=rect_lattice_vec,

         - New lattice vectors should be expanded under
           the basis of the old lattice vectors
        '''
        N_Lattice = CoordList.__len__()

        # Number of sites
        SiteNum = self.SiteNum*N_Lattice - eliminate.__len__()

        # TODO: Algorithm
        # 1: get a list of site number data [Coord1,Coord2,...] and [site1,site2, ...]
        #    corresponding to new site indices
        # 2: Traverse all the couplings for all cells
        #    2.1 Check whether the coordinate and index of the start site in the data lists
        #    2.2 get the new coordinate and new index of the destination (a subroutine)

        # Lattice vector
        NewLatticeVec = np.array(NewLatticeVec, dtype=int)
        LatticeVec = np.dot(self.LatticeVec, NewLatticeVec)

        # Coordinate of sites
        SiteData = []
        NewSiteCoord = []
        Center_Coord = np.array([0 for i in range(self.dim)],dtype=float)
        for Cell_index in range(N_Lattice):
            if(CoordList[Cell_index].__len__() != self.dim):
                raise ValueError("Error! Dimension does not match! In coordinate list No. %d"%(Cell_index))
            for CurrSiteIndex in range(self.SiteNum):
                CurrCellCoord = CoordList[Cell_index]
                if(eliminate.count((CurrCellCoord,CurrSiteIndex)) == 0):
                    SiteData.append((CurrCellCoord,CurrSiteIndex))
                    # Calculate new site coordinate
                    CurrCellCoord_arr = np.array(CurrCellCoord)
                    CurrSiteCoord_arr = np.array(self.SiteCoord[CurrSiteIndex])
                    NewSiteCoord.append(CurrCellCoord_arr + CurrSiteCoord_arr)
            for i in range(self.dim):
                Center_Coord[i] += CoordList[Cell_index][i]
        # print(Center_Coord)
        Center_Coord /= N_Lattice
        NewSiteCoord_arr = np.array(NewSiteCoord)
        SiteCoord = np.dot(NewSiteCoord_arr,LA.inv(NewLatticeVec).transpose())

        # Count Interactions
        InCell = []
        InterCell = []

        ZeroTuple = tuple([0 for j in range(self.dim)])

        for Cell_index in range(N_Lattice):
            for Incell_action in self.InCell:
                SourceIndex = Incell_action[0]
                DestIndex = Incell_action[1]
                SourceCoord = CoordList[Cell_index]
                DestCoord = CoordList[Cell_index]
                if(SiteData.count((SourceCoord,SourceIndex))):
                    NewSourceSiteIndex = SiteData.index((SourceCoord,SourceIndex))
                    NewDestCoord,NewDestSiteIndex = get_new_site_index(DestCoord,
                                                               DestIndex,
                                                               SiteData,
                                                               NewLatticeVec,
                                                               Center_Coord)
                    if(NewDestCoord == ZeroTuple):
                        # In-cell coupling
                        InCell.append([NewSourceSiteIndex,NewDestSiteIndex,Incell_action[2]])
                    else:
                        # Inter-cell coupling
                        InterCell.append([NewSourceSiteIndex,NewDestSiteIndex,Incell_action[2],
                                          NewDestCoord])

            for Intercell_action in self.InterCell:
                SourceIndex = Intercell_action[0]
                DestIndex = Intercell_action[1]
                SourceCoord = CoordList[Cell_index]
                CouplingDirection = Intercell_action[3]
                DestCoord = tuple([CoordList[Cell_index][j] + CouplingDirection[j] for j in range(self.dim)])
                if (SiteData.count((SourceCoord, SourceIndex))):
                    NewSourceSiteIndex = SiteData.index((SourceCoord, SourceIndex))
                    NewDestCoord, NewDestSiteIndex = get_new_site_index(DestCoord,
                                                                        DestIndex,
                                                                        SiteData,
                                                                        NewLatticeVec,
                                                                        Center_Coord)
                    if (NewDestCoord == ZeroTuple):
                        # In-cell coupling
                        InCell.append([NewSourceSiteIndex, NewDestSiteIndex, Intercell_action[2]])
                    else:
                        # Inter-cell coupling
                        InterCell.append([NewSourceSiteIndex, NewDestSiteIndex, Intercell_action[2],
                                          NewDestCoord])

        return TightBindingModel(self.dim,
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
        
    # def plot_lattice(self,Data = None, ShowCoupling = False, cmap = None):
    #     # plot 2D lattice or 3D lattice
    #     fig = plt.figure()
    #     Coords = [[self.SiteCoord[i][j] for i in range(self.SiteNum)] for j in range(self.dim)]
    #     Coords = self.lattice2cart(np.array(Coords))
    #     N_from = []
    #     N_to = []
    #     InnerText = []
    #     for item in self.InCell:
    #         if(item[0]!=item[1]):
    #             N_from.append(item[0])
    #             N_to.append(item[1])
    #             if(ShowCoupling):
    #                 if(item[2].type == complex):
    #                     InnerText.append("%.1f%+.1fi"%(item[2].real,item[2].imag))
    #                 else:
    #                     InnerText.append("%.1f"%(item[2]))
    #     InnerFromCoords = Coords[:,N_from]
    #     InnerDVec = Coords[:,N_to] - Coords[:,N_from]
    #
    #     N_from = []
    #     N_to = []
    #     OuterText = []
    #     NextLatticeVec = np.zeros((self.dim,self.InterCell.__len__()),dtype=float)
    #     for i,item in enumerate(self.InterCell):
    #         NextCell = np.array(item[3])
    #         NextLatticeVec[:,i] = self.lattice2cart(NextCell)
    #         N_from.append(item[0])
    #         N_to.append(item[1])
    #         if(ShowCoupling):
    #             if (item[2].type == complex):
    #                 OuterText.append("%.1f%+.1fi" % (item[2].real, item[2].imag))
    #             else:
    #                 OuterText.append("%.1f" % (item[2]))
    #     OuterFromCoords = Coords[:,N_from]
    #     OuterDVec = (Coords[:,N_to] + NextLatticeVec - Coords[:,N_from])
    #     if(self.dim == 1):
    #         ax = fig.gca()
    #         if(type(Data) == type(None)):
    #             ax.scatter(Coords[0,:],np.zeros_like(Coords[0,:]),marker='o')
    #         else:
    #             sca = ax.scatter(Coords,np.zeros_like(Coords),s=200,marker='o',c = Data,cmap=cmap)
    #             plt.colorbar(sca)
    #         ax.quiver(InnerFromCoords[0,:], np.zeros_like(InnerFromCoords[0,:]),
    #                   InnerDVec[0,:],np.zeros_like(InnerDVec[0,:]),
    #                   scale=1, linewidth=0.1, angles='xy', scale_units='xy')
    #         if(ShowCoupling):
    #             ax.quiver(OuterFromCoords[0, :], np.zeros_like(OuterFromCoords[0, :]),
    #                       OuterDVec[0, :], np.zeros_like(OuterDVec[0, :]),
    #                       scale=1, linewidth=0.05, angles='xy', scale_units='xy')
    #         plt.axis('equal')
    #         return fig
    #     elif(self.dim == 2):
    #         ax = fig.gca()
    #         if(type(Data) == type(None)):
    #             ax.scatter(Coords[0,:],Coords[1,:],marker='o')
    #         else:
    #             sca = ax.scatter(Coords[0,:],Coords[1,:],s=200,marker='o',c=Data,cmap=cmap)
    #             plt.colorbar(sca)
    #         ax.quiver(InnerFromCoords[0,:],InnerFromCoords[1,:],
    #                   InnerDVec[0,:],InnerDVec[1,:],
    #                   scale=1, linewidth=0.1,color='k', angles='xy', scale_units='xy')
    #         if(ShowCoupling):
    #             ax.quiver(OuterFromCoords[0,:],OuterFromCoords[1,:],
    #                       OuterDVec[0,:],OuterDVec[1,:],
    #                       scale=1, linewidth=0.1,color='r', angles='xy', scale_units='xy')
    #         plt.axis('equal')
    #         return fig
    #     elif(self.dim == 3):
    #         raise Exception("Not support yet!")
    #     else:
    #         raise ValueError("Dimension error!")

    def add_coupling_term(self,term:list):
        if(term.__len__() == 3):
            self.InCell.append(term)
        elif(term.__len__() == 4):
            self.InterCell.append(term)
        else:
            raise ValueError("Error coupling term format")

    def truncate(self,truncate_dim:int=0):
        dim = self.dim - 1
        InCell = self.InCell
        # Inter-cell coupling: cut off all the coupling along the truncated dimension, and reduce the
        # dimension of the vector of coupling direction
        InterCell = []
        for item in self.InterCell:
            InterCellCoup = item[3]
            if(abs(InterCellCoup[truncate_dim])<1e-6):
                TrunInterCellCoup = list(InterCellCoup)
                TrunInterCellCoup.pop(truncate_dim)
                TrunInterCellCoup = tuple(TrunInterCellCoup)
                InterCell.append([item[0],item[1],item[2],TrunInterCellCoup])
        # Lattice vectors:
        LatticeVec = np.delete(self.LatticeVec,truncate_dim,axis=1)
        Truncated_Model = TightBindingModel(dim,self.SiteNum,LatticeVec,
                                            InCell,InterCell)
        NewSiteCoord = []
        for coord in self.SiteCoord:
            CoordLat = self.lattice2cart(coord)
            NewSiteCoord.append(tuple(Truncated_Model.cart2lattice(CoordLat)))
        Truncated_Model.SiteCoord = NewSiteCoord
        return Truncated_Model

    def save_to_file(self,filename:str):
        # save tight-binding model to csv file
        outfile = open(filename,'w')

        # dim 
        print("dim",file=outfile)
        print(self.dim,file=outfile)
        
        # SiteNum
        print("SiteNum",file=outfile)
        print(self.SiteNum,file=outfile)

        # Lattice vector
        print("LatticeVector",file=outfile)
        for dx in range(self.dim):
            print(list(self.LatticeVec[dx,:]),file=outfile)

        # SiteCoords
        print("SiteCoord",file=outfile)
        for item in self.SiteCoord:
            print(list(item),file=outfile)

        # InCell
        print("InCell",file=outfile)
        for item in self.InCell:
            print(item,file=outfile)
        print("END",file=outfile)

        # InterCell
        print("InterCell",file=outfile)
        for item in self.InterCell:
            print(item,file=outfile)
        print("END",file=outfile)
        outfile.close()

    def load_from_file(self,filename):
        # load model from csv
        infile = open(filename,'r')
        curr_line = infile.readline()
        # mode and mode_str
        counter = 0
        mode_str = ['dim','SiteNum','LatticeVector',
                    'SiteCoord','InCell','InterCell']
        IDLE_MODE = len(mode_str)
        mode = IDLE_MODE

        while curr_line:
            if(mode == 0):
                # "dim" mode
                dim = int(eval(curr_line))
                mode = IDLE_MODE
            elif(mode == 1):
                # "SiteNum" mode
                SiteNum = int(eval(curr_line))
                mode = IDLE_MODE
            elif(mode == 2):
                # "LatticeVector" mode
                LatticeVec.append(eval(curr_line))
                counter -= 1
                if(counter == 0):
                    mode = IDLE_MODE
            elif(mode == 3):
                # "SiteCoord" mode
                SiteCoord.append(eval(curr_line))
                counter -= 1
                if(counter == 0):
                    mode = IDLE_MODE
            elif(mode == 4):
                # "InCell" mode
                if('END' in curr_line):
                    mode = IDLE_MODE
                else:
                    InCell.append(eval(curr_line))
            elif(mode == 5):
                # "InterCell" mode
                if("END" in curr_line):
                    mode = IDLE_MODE
                else:
                    InterCell.append(eval(curr_line))
            elif(mode == IDLE_MODE):
                if(counter != 0):
                    raise ValueError("'counter' is not set to 0 in idle mode!\n")
                # jump mode
                idle = True
                for mode in range(IDLE_MODE):
                    if(mode_str[mode] in curr_line):
                        idle = False
                        break
                if(idle):
                    mode = IDLE_MODE
                else:
                    if(mode == 2):
                        # Lattice vector
                        if(not 'dim' in locals()):
                            raise ValueError("'dim' must be defined before 'LatticeVector'!\n")
                        counter = dim
                        if(not 'LatticeVec' in locals()):
                            LatticeVec = []
                    if(mode == 3):
                        # SiteCoord
                        if(not 'SiteNum' in locals()):
                            raise ValueError("'SiteNum' must be defined before 'SiteCoord'!\n")
                        counter = SiteNum
                        if(not 'SiteCoord' in locals()):
                            SiteCoord = []
                    if(mode == 4):
                        if(not 'InCell' in locals()):
                            InCell = []
                    if(mode == 5):
                        if(not 'InterCell' in locals()):
                            InterCell = []
            curr_line = infile.readline()
        infile.close()
        if('SiteCoord' in locals()):
            self.__init__(dim,SiteNum,LatticeVec,InCell,InterCell,SiteCoord)
        else:
            self.__init__(dim=dim, SiteNum=SiteNum, LatticeVec=LatticeVec,
                          InCell=InCell, InterCell=InterCell)
        # print(dim)
        # print(SiteNum)
        # print(SiteCoord)
        # print(LatticeVec)
        # print(InCell)
        # print(InterCell)

    def generate_OBC_bulk(self, Coords:list):
        # Generate an array of points for bulk Hamiltonian
        #   Coords: coordinates of the points
        SiteNum = self.SiteNum
        N_sites = SiteNum*len(Coords)

        I = []
        J = []
        val = []

        # traverse the coordinates
        for cell_id, curr_coord in enumerate(Coords):
            mat_id_bias = cell_id * SiteNum
            for incell_terms in self.InCell:
                J.append(mat_id_bias + incell_terms[0])
                I.append(mat_id_bias + incell_terms[1])
                val.append(incell_terms[2])
            for intercell_terms in self.InterCell:
                displacement = intercell_terms[3]
                next_coord = tuple([curr_coord[j] + displacement[j] for j in range(self.dim)])
                if (Coords.count(next_coord)):
                    next_id = Coords.index(next_coord)
                    next_mat_id_bias = next_id * SiteNum
                    J.append(mat_id_bias + intercell_terms[0])
                    I.append(next_mat_id_bias + intercell_terms[1])
                    val.append(intercell_terms[2])

        H = sparse.coo_matrix((val,(I,J)),shape = (N_sites,N_sites))
        return H

    def join(self, another, direction:int, inter_hopping:dict):
        # check transverse lattice vectors
        if(self.dim != another.dim):
            raise ValueError("Two models must have the same dim!")
        for curr_dim in range(self.dim):
            if(curr_dim == direction):
                continue
            curr_trans_lattice = self.LatticeVec[:,curr_dim]
            another_trans_lattice = another.LatticeVec[:, curr_dim]
            if(np.max(np.abs(curr_trans_lattice - another_trans_lattice)) > 1e-16):
                raise ValueError("Two models must have the same transverse lattice vector!")

        InCell = self.InCell.copy()
        InterCell = []

        for j, coupling_term in another.InCell:
            InCell.append([coupling_term[0]+self.SiteNum, coupling_term[1] + self.SiteNum, coupling_term[2]])

        for j, coupling_term in self.InterCell:
            coupling_vector = coupling_term[3]
            # check whether the coupling direction is the join direction
            is_join_direction = True
            for k in range(coupling_vector):
                if(k == direction):
                    continue
                if(coupling_vector[k] != 0):
                    is_join_direction = False
                    break

            # if not join direction, append to intercell
            if(not is_join_direction):
                InterCell.append([coupling_term[0], coupling_term[1], coupling_term[2], coupling_term[3]])


        for j, coupling_term in another.InterCell:
            coupling_vector = coupling_term[3]
            # check whether the coupling direction is the join direction
            is_join_direction = True
            for k in range(coupling_vector):
                if(k == direction):
                    continue
                if(coupling_vector[k] != 0):
                    is_join_direction = False
                    break

            # if not join direction, append to intercell
            if(not is_join_direction):
                InterCell.append([coupling_term[0] + self.SiteNum, coupling_term[1] + self.SiteNum, coupling_term[2], coupling_term[3]])
                
        for coupling_term in inter_hopping:
            # coupling_term = [left_id, right_id, val, direction(+1: left to right, -1 right to left)]
            if (coupling_term[3] < 0):
                if(coupling_term[0] < 0):   # right to left
                    InCell.append([coupling_term[1]+self.SiteNum, coupling_term[0] + self.SiteNum, coupling_term[2]])
                else:
                    coupling_vec = np.zeros((self.dim,), dtype = int)
                    coupling_vec[direction] = 1
                    InterCell.append([self.SiteNum + another.SiteNum + coupling_term[1], coupling_term[0],  coupling_term[2], tuple(coupling_vector)])
            else: # left to right
                if(coupling_term[0] < 0): 
                    InCell.append([coupling_term[0] + self.SiteNum, coupling_term[1] + self.SiteNum, coupling_term[2]])
                else:
                    coupling_vec = np.zeros((self.dim,), dtype = int)
                    coupling_vec[direction] = -1
                    InterCell.append([coupling_term[0], self.SiteNum + another.SiteNum + coupling_term[1], coupling_term[2], tuple(coupling_vector)])

        LatticeVec = self.LatticeVec.copy()
        LatticeVec[:, direction] += another.LatticeVec[:, direction]
        return TightBindingModel(self.dim, self.SiteNum + another.SiteNum, LatticeVec, InCell, InterCell)

        

# Test
if __name__ == '__main__':
    dim = 2
    siteNum = 3
    LatticeVec = [[cos(0),cos(pi/3)],
                  [sin(0),sin(pi/3)]]
    u = 1
    v = 0.5
    w = 0.1
    InCell = [[0, 1, v],
              [1, 0, v],
              [1, 2, u],
              [2, 1, u]]
    InterCell = [[0, 2, w, (-1,-1)],
                 [2, 0, w, (1,1)],
                 [1, 1, w, (2,0)],
                 [1, 1, w, (-2,0)],
                 [0, 0, w, (2,1)],
                 [0, 0, w, (-2,-1)],
                 [2, 2, w, (0,2)],
                 [2, 2, w, (0,-2)]
                 ]
    tb = TightBindingModel(dim=dim, SiteNum=siteNum, LatticeVec=LatticeVec,
                           InCell=InCell, InterCell=InterCell)
    tb.save_to_file('test.txt')
    # E_list,beta_list = tb.get_GBZ()
    # np.savetxt("E_list.csv",E_list,delimiter=',')
    # np.savetxt("Beta_list.csv",beta_list,delimiter=',')
    # tb.add_coupling_term([0,1,5,(-1,)])
    # print(tb.InCell)
    # print(tb.InterCell)
    tb_trun = tb.truncate(0)
    print(tb_trun.dim)
    print(tb_trun.SiteNum)
    print(tb_trun.SiteCoord)
    print(tb_trun.InCell)
    print(tb_trun.InterCell)
    print(tb_trun.LatticeVec)
    print(tb_trun.ReciproticalVec)
    print(tb_trun.FarthestCoupling)