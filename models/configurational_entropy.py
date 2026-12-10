"""First-shell chemical order and SRD entropy on a periodic B2 lattice.
Species: 1=Ni, 2=Ti. Fully occupied lattices only.
"""
import numpy as np
from itertools import product


def occupations_from_data(path, size, tolerance=1e-4):
    """Read initial cubic LAMMPS atomic data, mapping coordinates to B2 sites."""
    lines = open(path).readlines()
    bounds = {}
    for line in lines:
        t = line.split()
        if len(t)==4 and t[2] in ('xlo','ylo','zlo'):
            bounds[t[2][0]] = tuple(map(float,t[:2]))
    lo = np.array([bounds[k][0] for k in 'xyz'])
    lengths = np.array([bounds[k][1]-bounds[k][0] for k in 'xyz'])
    if not np.allclose(lengths,lengths[0]):
        raise ValueError('Expected cubic box')
    start = next(i for i,l in enumerate(lines) if l.split('#')[0].strip()=='Atoms')
    occ = np.zeros((size,size,size,2),dtype=int)
    for line in lines[start+1:]:
        t=line.split('#')[0].split()
        if not t: continue
        if not t[0].isdigit(): break
        if len(t) not in (5,8): raise ValueError('Expected atomic data format')
        species=int(t[1]); r=(np.array(list(map(float,t[2:5])))-lo)*2*size/lengths
        q=np.rint(r).astype(int)
        if np.max(abs(r-q))>tolerance or not np.all(q%2==q[0]%2):
            raise ValueError('Coordinates are not ideal B2 sites')
        idx=tuple((q//2)%size)+(q[0]%2,)
        if occ[idx] or species not in (1,2): raise ValueError('Invalid or duplicate occupation')
        occ[idx]=species
    if np.any(occ==0): raise ValueError('Vacancies or missing sites: binary model not applicable')
    return occ


def pair_statistics(occ):
    occ=np.asarray(occ)
    if occ.ndim!=4 or occ.shape[-1]!=2 or not np.all(np.isin(occ,[1,2])):
        raise ValueError('Expected fully occupied (nx,ny,nz,2) B2 array')
    a,b=occ[...,0],occ[...,1]
    counts=np.zeros((2,2),dtype=np.int64)
    for shift in product((0,1),repeat=3):
        neighbor=np.roll(b,shift,axis=(0,1,2))
        counts+=np.bincount((2*(a-1)+neighbor-1).ravel(),minlength=4).reshape(2,2)
    counts=counts+counts.T
    joint=counts/counts.sum()
    c=joint.sum(axis=1)
    if np.any(c==0): raise ValueError('Both species required')
    alpha=1-joint/np.outer(c,c)
    return c,joint,alpha


def entropy_srd(joint):
    """Legacy conf_entropy.py formula rewritten using directed pair probabilities."""
    p=np.asarray(joint,dtype=float)
    if p.shape!=(2,2) or np.any(p<0) or not np.isclose(p.sum(),1) or not np.allclose(p,p.T):
        raise ValueError('Expected normalized symmetric binary pair probabilities')
    # Original logarithms are log((p_ij+p_other,j)/p_ij).
    c=p.sum(axis=0)
    i,j=np.nonzero(p>0)
    return float(np.sum(p[i,j]*np.log(c[j]/p[i,j])))


def entropy_ideal_sublattices(occ):
    p=np.array([np.mean(occ[...,i]==1) for i in (0,1)])
    q=np.stack([p,1-p]); q=q[q>0]
    return float(-np.sum(q*np.log(q))/2)


def analyze(occ):
    c,p,alpha=pair_statistics(occ)
    return dict(x_Ni=float(c[0]), alpha_NiNi=float(alpha[0,0]),
                alpha_NiTi=float(alpha[0,1]),alpha_TiNi=float(alpha[1,0]),
                alpha_TiTi=float(alpha[1,1]),s_conf_srd_kB=entropy_srd(p),
                s_conf_ideal_sublattice_kB=entropy_ideal_sublattices(occ))

if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_file'); parser.add_argument('--size',type=int,default=20)
    args=parser.parse_args()
    print(json.dumps(analyze(occupations_from_data(args.data_file,args.size)),indent=2))
