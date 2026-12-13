"""Run from NiTi repository root; benchmark Phonopy using HELD 2.0 NPZ."""
import argparse, json, time, subprocess, sys, resource
from pathlib import Path
import numpy as np


def worker(args):
    from models.HELD import HELD, LABELS, SM
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from scipy.constants import Planck, Boltzmann
    import phonopy
    t0 = time.perf_counter()
    with np.load(args.input, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['labels'], LABELS)
        a, T = float(z['a_A']), float(z['temperature_K'])
        t = z['time_ps']; valid = z['fit_valid']; phi = z['phi_steps']
    prod = valid & (t >= 100 - 1e-8)
    sampled = prod & np.isclose(t/100, np.rint(t/100), atol=1e-8, rtol=0)
    assert prod.any() and sampled.any()
    assert np.isfinite(phi[:,prod]).all()
    np.testing.assert_allclose(SM @ phi[:,prod], 0, atol=1e-8)
    models = np.column_stack((phi[:,prod].mean(axis=1), phi[:,sampled].mean(axis=1), phi[:,sampled]))
    n = args.worker
    unit = PhonopyAtoms(symbols=['Ni','Ti'], masses=[58.690,47.880], cell=a*np.eye(3), scaled_positions=[[0,0,0],[.5,.5,.5]])
    phonon = Phonopy(unit, supercell_matrix=n*np.eye(3,dtype=int), primitive_matrix=np.eye(3))
    xyz = np.mod(phonon.supercell.positions, n*a)
    sub = np.array([0 if s=='Ni' else 1 for s in phonon.supercell.symbols])
    geom = HELD(xyz,a,n*a,sub)
    # HELD terms are Hessian entries in Phonopy's own atom order.
    terms = [(r//3,j,r%3,y,c,s) for r,j,y,c,s in geom.terms]
    N = len(xyz)
    def assign(p):
        fc = np.zeros((N,N,3,3), dtype=np.double)
        for i,j,x,y,c,s in terms:
            fc[i,j,x,y] = np.round(s*p[c],5)
        if not np.allclose(fc,fc.transpose(1,0,3,2),atol=1e-10,rtol=0):
            raise ValueError('Hessian symmetry failed')
        if np.max(np.abs(fc.sum(axis=1))) > 1e-3:
            raise ValueError('Acoustic sum rule failed')
        phonon.force_constants = fc
    setup = time.perf_counter()-t0
    def entropy(f,w):
        good = f > 1e-4
        x = Planck*1e12*f[good]/(Boltzmann*T)
        v = np.zeros_like(f)
        v[good] = x*np.exp(-x)/(-np.expm1(-x))-np.log(-np.expm1(-x))
        return [np.sum(w[:,None]*v)/(2*w.sum()), np.sum(w[:,None]*(f < -1e-4))/(6*w.sum()), np.sum(w[:,None]*~good)/(6*w.sum())]
    G=[0,0,0]; X=[0,.5,0]; M=[.5,.5,0]; R=[.5,.5,.5]
    paths=[np.linspace(u,v,201) for u,v in [(G,X),(X,M),(M,G),(G,R),(R,X),(M,R)]]
    spectra=[]; stats=[]; timings=[]
    for k,p in enumerate(models.T):
        start=time.perf_counter(); assign(p)
        phonon.run_mesh([20]*3,with_eigenvectors=False,is_mesh_symmetry=True,is_gamma_center=False)
        mesh=phonon.get_mesh_dict(); f=np.asarray(mesh['frequencies']).copy(); w=np.asarray(mesh['weights']).copy(); q=np.asarray(mesh['qpoints']).copy()
        if k==0: q0,w0=q,w
        else:
            np.testing.assert_allclose(q,q0,atol=1e-12); np.testing.assert_array_equal(w,w0)
        spectra.append(f); stats.append(entropy(f,w)); timings.append(time.perf_counter()-start)
        if k==0:
            start=time.perf_counter(); phonon.run_band_structure(paths,with_eigenvectors=False)
            band=np.asarray(phonon.get_band_structure_dict()['frequencies']); band_time=time.perf_counter()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/f'phonopy_{n}.npz', frequencies=np.array(spectra), qpoints=q0, weights=w0, band=band, stats=np.array(stats), sample_times=t[sampled], timings=timings)
    info=dict(n=n,atoms=N,production=int(prod.sum()),sampled=int(sampled.sum()),setup_s=setup,bvk_mesh_s=timings[0],bvk_band_s=band_time,bvk_plus_s=sum(timings[2:]),total_s=time.perf_counter()-t0,peak_RSS_MiB=rss,phonopy_version=phonopy.__version__)
    (out/f'phonopy_{n}.json').write_text(json.dumps(info,indent=2)); print(json.dumps(info),flush=True)


def main(args):
    import csv
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    for n in args.sizes:
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--input',args.input,'--output',args.output,'--worker',str(n)],check=True)
    ref=max(args.sizes)
    rows=[]
    with np.load(out/f'phonopy_{ref}.npz') as r:
        for n in args.sizes:
            with np.load(out/f'phonopy_{n}.npz') as z:
                np.testing.assert_allclose(z['qpoints'],r['qpoints'],atol=1e-12); np.testing.assert_array_equal(z['weights'],r['weights']); np.testing.assert_array_equal(z['sample_times'],r['sample_times'])
                s=z['stats']; rs=r['stats']; info=json.loads((out/f'phonopy_{n}.json').read_text())
                info.update(S_BvK=s[0,0],S_BvK_sampled=s[1,0],S_BvK_plus=s[2:,0].mean(),S_BvK_plus_std=s[2:,0].std(ddof=1),max_mesh_delta_THz=float(np.max(abs(z['frequencies']-r['frequencies']))),max_band_delta_THz=float(np.max(abs(z['band']-r['band']))),max_entropy_delta=float(np.max(abs(s[:,0]-rs[:,0]))),max_imaginary_fraction_delta=float(np.max(abs(s[:,1]-rs[:,1]))),max_excluded_fraction_delta=float(np.max(abs(s[:,2]-rs[:,2]))))
                info['pass']=bool(info['max_mesh_delta_THz']<1e-5 and info['max_band_delta_THz']<1e-5 and info['max_entropy_delta']<1e-7 and info['max_imaginary_fraction_delta']<1e-12 and info['max_excluded_fraction_delta']<1e-12)
                rows.append(info)
    with (out/'benchmark.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)
    print('Results:',out/'benchmark.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',default='simulations/simulation002043/held.npz'); p.add_argument('--output',default='analysis_HELD/phonopy_benchmark'); p.add_argument('--sizes',nargs='+',type=int,default=[4,6,8,10]); p.add_argument('--worker',type=int); args=p.parse_args()
    if args.worker: worker(args)
    else: main(args)
