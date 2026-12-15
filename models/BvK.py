"""Effective five-shell B2 phonons from HELD 2.0 parameters."""
import numpy as np
from scipy.constants import Planck, Boltzmann, electron_volt
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from .HELD import HELD, LABELS, SM

class BvK:
    def __init__(self, a, n=4, mesh=(20,20,20), frequency_tol=1e-4, masses=(58.690,47.880)):
        if n < 4 or a <= 0 or min(mesh)<1 or frequency_tol<=0:
            raise ValueError('Invalid B2 geometry or mesh settings')
        self.mesh = tuple(mesh)
        self.tol = frequency_tol
        masses=np.asarray(masses,float)
        if masses.shape!=(2,) or not np.isfinite(masses).all() or np.any(masses<=0): raise ValueError("Invalid masses")
        unit = PhonopyAtoms(symbols=['Ni','Ti'], masses=masses, cell=a*np.eye(3), scaled_positions=[[0,0,0],[.5,.5,.5]])
        self.phonon = Phonopy(unit, supercell_matrix=n*np.eye(3,dtype=int), primitive_matrix=np.eye(3))
        xyz = np.mod(self.phonon.supercell.positions,n*a)
        sub = np.array([0 if s=='Ni' else 1 for s in self.phonon.supercell.symbols])
        geom = HELD(xyz,a,n*a,sub)
        self.terms = [(r//3,j,r%3,y,c,s) for r,j,y,c,s in geom.terms]
        self.N = len(xyz)

    def assign(self, phi):
        phi = np.asarray(phi,float)
        if phi.shape != (22,) or not np.isfinite(phi).all():
            raise ValueError('Expected 22 finite BvK parameters')
        np.testing.assert_allclose(SM@phi,0,atol=1e-8,rtol=0)
        fc = np.zeros((self.N,self.N,3,3))
        for i,j,x,y,c,s in self.terms:
            fc[i,j,x,y] = np.round(s*phi[c],5)
        np.testing.assert_allclose(fc,fc.transpose(1,0,3,2),atol=1e-10,rtol=0)
        if np.max(abs(fc.sum(axis=1))) > 1e-3:
            raise ValueError('Acoustic sum rule failed')
        self.phonon.force_constants = fc

    def evaluate(self, phi, T):
        if not np.isfinite(T) or T<=0: raise ValueError('T must be positive')
        self.assign(phi)
        self.phonon.run_mesh(self.mesh,with_eigenvectors=False,is_mesh_symmetry=True,is_gamma_center=False)
        m = self.phonon.get_mesh_dict()
        f,w,q = (np.asarray(m[k]).copy() for k in ('frequencies','weights','qpoints'))
        if f.shape != (len(w),6) or not np.isfinite(f).all(): raise ValueError('Invalid phonon spectrum')
        good = f > self.tol
        x = Planck*1e12*f[good]/(Boltzmann*T)
        e = Planck*1e12*f[good]/electron_volt
        d = -np.expm1(-x)
        S,U,F = (np.zeros_like(f) for _ in range(3))
        S[good] = x*np.exp(-x)/d-np.log(d)
        U[good] = e*(.5+np.exp(-x)/d)
        F[good] = .5*e+Boltzmann*T/electron_volt*np.log(d)
        avg = lambda v: float(np.sum(w[:,None]*v)/(2*w.sum()))
        stats = dict(Svib_kB_atom=avg(S), Uvib_eV_atom=avg(U), Fvib_eV_atom=avg(F), imaginary_fraction=avg(f < -self.tol)/3, excluded_fraction=avg(~good)/3)
        return stats,f,w,q

    def dispersion(self, phi, points=201):
        self.assign(phi)
        G,X,M,R = [0,0,0],[0,.5,0],[.5,.5,0],[.5,.5,.5]
        paths = [np.linspace(u,v,points) for u,v in [(G,X),(X,M),(M,G),(G,R),(R,X),(M,R)]]
        self.phonon.run_band_structure(paths,with_eigenvectors=False)
        b=self.phonon.get_band_structure_dict()
        return np.array(paths),np.asarray(b['frequencies']),np.asarray(b['distances'])
