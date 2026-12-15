"""Five-shell effective B2 HELD, with bounded frame memory."""
import numpy as np
from scipy.spatial import cKDTree

LABELS = ['A0xx','B0xx','C1xx','C1xy','A2xx','A2yy','B2xx','B2yy','A3xx','A3yy','A3yz','B3xx','B3yy','B3yz','C4xx','C4yy','C4xy','C4yz','A5xx','A5xy','B5xx','B5xy']
SM = np.array([[1,0,8,0,2,4,0,0,4,8,0,0,0,0,8,16,0,0,8,0,0,0],[0,1,8,0,0,0,2,4,0,0,0,4,8,0,8,16,0,0,0,0,8,0]],float)

class HELD:
    def __init__(self, ideal, a, L, sublattice, reference_positions=None, align=False):
        self.ideal=np.asarray(ideal,float); self.L=L; self.n=len(ideal)
        self.reference = self.ideal.copy() if reference_positions is None else np.asarray(reference_positions,float).copy()
        if self.reference.shape != self.ideal.shape or not np.isfinite(self.reference).all(): raise ValueError("Invalid reference positions")
        self.align = align
        sub=np.asarray(sublattice,int)
        if L/a < 4 or set(sub)!= {0,1}: raise ValueError('Invalid B2 geometry')
        tree=cKDTree(np.mod(self.ideal,L),boxsize=L)
        distances,j=tree.query(np.mod(self.ideal,L),k=59)
        i=np.repeat(np.arange(self.n),59); j=j.ravel(); d=distances.ravel()
        v=self.ideal[j]-self.ideal[i]; v-=L*np.rint(v/L)
        s=np.where(v<0,-1.,1.); self.terms=[]
        for shell,(radius,count) in enumerate(zip([0,np.sqrt(3)/2,1,np.sqrt(2),np.sqrt(11)/2,np.sqrt(3)],[1,8,6,12,24,8])):
            m=np.isclose(d,radius*a,atol=1e-7,rtol=0)
            if not np.all(np.bincount(i[m],minlength=self.n)==count): raise ValueError(f'Bad shell {shell}')
            ii,jj,vv,ss=i[m],j[m],v[m],s[m]
            if not np.all((sub[ii]!=sub[jj]) == (shell in (1,4))): raise ValueError('Invalid sublattice mapping')
            for x in range(3):
                for y in range(3):
                    diag=x==y; b=sub[ii]; long=np.argmax(abs(vv),axis=1); zero=np.argmin(abs(vv),axis=1)
                    if shell==0: col=b if diag else np.full(len(ii),-1)
                    elif shell==1: col=np.full(len(ii),2 if diag else 3)
                    elif shell==2: col=4+2*b+(x!=long) if diag else np.full(len(ii),-1)
                    elif shell==3: col=8+3*b+(x!=zero) if diag else np.where((x!=zero)&(y!=zero),10+3*b,-1)
                    elif shell==4: col=14+(x!=long) if diag else np.where((x==long)|(y==long),16,17)
                    else: col=18+2*b+(not diag)
                    keep=col>=0
                    self.terms.append((3*ii[keep]+x,jj[keep],y,col[keep],ss[keep,x]*ss[keep,y]))
    def matrix(self, positions):
        u=np.asarray(positions)-self.ideal; u-=self.L*np.rint(u/self.L)
        if self.align: u-=u.mean(axis=0)
        u-=self.reference-self.ideal
        u-=self.L*np.rint(u/self.L)
        U=np.zeros((3*self.n,22))
        for i,j,y,c,s in self.terms: np.add.at(U,(i,c),s*u[j,y])
        return U
    def fit(self, positions, forces):
        U=self.matrix(positions); A=np.vstack((U,SM)); b=np.r_[-np.asarray(forces).ravel(),0.,0.]
        if np.linalg.matrix_rank(A)!=22: raise ValueError('Rank deficient HELD fit')
        phi=np.linalg.pinv(A)@b; phi[:2]=-SM[:,2:]@phi[2:]
        return phi, np.sqrt(np.mean((U@phi-b[:-2])**2))


class VacancyHELD(HELD):
    """Occupied-bond regression; return periodic B2 coefficients."""
    def __init__(self, ideal, a, L, sublattice, site_indices, reference_displacements):
        super().__init__(ideal,a,L,sublattice)
        self.idx=np.asarray(site_indices,int)
        self.xyz=self.ideal[self.idx]
        self.ref=np.asarray(reference_displacements,float)
        occupied=np.zeros(self.n,bool); occupied[self.idx]=True
        self.rows=(3*self.idx[:,None]+np.arange(3)).ravel()
        terms=[]
        for r,j,y,c,s in self.terms:
            keep=occupied[r//3]&occupied[j]&(c>=2)
            terms.append(tuple(np.broadcast_to(v,keep.shape)[keep] for v in (r,j,y,c,s)))
        self.terms=terms

    def matrix_displacements(self,u):
        full=np.zeros((self.n,3)); full[self.idx]=u
        D=np.zeros((3*self.n,20))
        for r,j,y,c,s in self.terms:
            np.add.at(D,(r,c-2),s*(full[j,y]-full[r//3,y]))
        return D[self.rows]

    def matrix(self,positions):
        u=np.asarray(positions)-self.xyz
        u-=self.L*np.rint(u/self.L); u-=u.mean(axis=0)
        u-=self.ref; u-=self.L*np.rint(u/self.L)
        return self.matrix_displacements(u)

    def fit(self,positions,forces):
        D=self.matrix(positions); b=-np.asarray(forces).ravel()
        beta,_,rank,_=np.linalg.lstsq(D,b,rcond=None)
        if rank!=20: raise ValueError('Rank deficient local ASR fit')
        phi=np.r_[-SM[:,2:]@beta,beta]
        return phi,np.sqrt(np.mean((D@beta-b)**2))
