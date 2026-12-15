"""Convert held.npz to bvk.npz; no MD trajectory required."""
import argparse, hashlib, json, os, re, tempfile, time
from pathlib import Path
import numpy as np
import phonopy
from models.BvK import BvK, LABELS, SM
ROOT=Path(__file__).resolve().parent

def process(path,args):
    start=time.perf_counter()
    source=path/'held.npz'; out=path/'bvk.npz'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    settings=json.dumps(dict(n=args.supercell,mesh=args.mesh,start_ps=args.start_ps,interval_ps=args.interval_ps,frequency_tol=args.frequency_tol,band=args.band,dos=args.dos,dos_bin=args.dos_bin,save_mesh=args.save_mesh,phonopy_version=phonopy.__version__,schema_version=2,mass_model=args.mass_model),sort_keys=True)
    if out.exists() and not args.overwrite:
        with np.load(out,allow_pickle=False) as z:
            if str(z['settings'])==settings and str(z['held_sha256'])==digest:
                print(f'{path.name}: up to date',flush=True); return
        raise ValueError(f'{out}: settings or input changed; use --overwrite')
    with np.load(source,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['labels'],LABELS)
        if str(z['units'])!='eV/A^2': raise ValueError('Unexpected HELD units')
        a,T=float(z['a_A']),float(z['temperature_K'])
        masses=np.array([58.690,47.880])
        reference_model=str(z['reference_model']) if 'reference_model' in z else 'legacy_ideal'
        if args.mass_model=='virtual_crystal':
            if 'atom_types' not in z or 'sublattice' not in z: raise ValueError('Recompute HELD with updated ETL for virtual-crystal masses')
            types,sub=z['atom_types'],z['sublattice']
            masses=np.array([masses[types[sub==i]-1].mean() for i in range(2)])
        fraction=1-float(z['vacancy_fraction']) if 'vacancy_fraction' in z else 1.0
        method=str(z['method']) if 'method' in z else 'legacy'
        steps,t,phi,valid=(z[k].copy() for k in ('Step','time_ps','phi_steps','fit_valid'))
    if phi.shape!=(22,len(t)) or steps.shape!=t.shape or valid.shape!=t.shape or not np.all(np.diff(t)>0): raise ValueError('Invalid HELD arrays')
    mask=valid.astype(bool)&(t>=args.start_ps-1e-8)
    if args.interval_ps is not None:
        x=(t-args.start_ps)/args.interval_ps
        mask &= np.isclose(x,np.rint(x),atol=1e-8,rtol=0)
    p=phi[:,mask]; count=p.shape[1]
    if count==0 or not np.isfinite(p).all(): raise ValueError('No valid production data')
    np.testing.assert_allclose(SM@p,0,atol=1e-8,rtol=0)
    model=BvK(a,args.supercell,args.mesh,args.frequency_tol,masses=masses)
    mean=p.mean(axis=1)
    base,f0,w0,q0=model.evaluate(mean,T)
    data=dict(Step=steps[mask],time_ps=t[mask],phi_mean=mean,labels=np.array(LABELS),a_A=a,temperature_K=T,N_samples=count,mesh=np.array(args.mesh),phonopy_supercell=args.supercell,mesh_qpoints=q0,mesh_weights=w0,frequencies_BvK_THz=f0,settings=settings,held_sha256=digest,schema_version=1)
    data.update(mass_model=args.mass_model,masses_amu=masses,reference_model=reference_model,schema_version=2)
    series={k:[] for k in base}; spectra=[]
    # Signed-frequency histogram; includes unstable modes and integrates to 3 modes/atom.
    if args.dos:
        lo,hi=float(f0.min()),float(f0.max()); histograms=[]
    for i in range(count):
        stats,f,w,q=model.evaluate(p[:,i],T)
        np.testing.assert_allclose(q,q0,atol=1e-12,rtol=0); np.testing.assert_array_equal(w,w0)
        for k,v in stats.items(): series[k].append(v)
        if args.save_mesh or args.dos: spectra.append(f)
    for k,v in series.items():
        v=np.array(v); data[k]=v; data[k+'_BvK']=base[k]; data[k+'_BvK_plus']=v.mean(); data[k+'_BvK_plus_std']=v.std(ddof=1) if count>1 else np.nan
    data.update(vacancy_fraction=1-fraction,held_method=method)
    for key in ('Svib_kB_atom','Uvib_eV_atom','Fvib_eV_atom'):
        for suffix in ('','_BvK','_BvK_plus','_BvK_plus_std'):
            if key+suffix in data:
                data[key.replace('_atom','_site')+suffix]=fraction*data[key+suffix]
    if args.save_mesh: data['frequencies_BvK_plus_THz']=np.asarray(spectra)
    if args.dos:
        spectra=np.asarray(spectra); lo=min(lo,float(spectra.min())); hi=max(hi,float(spectra.max())); dx=args.dos_bin
        edges=np.arange(np.floor(lo/dx)-1,np.ceil(hi/dx)+2)*dx
        def dos(f): return np.histogram(f.ravel(),bins=edges,weights=np.broadcast_to(w0[:,None],f.shape).ravel())[0]/(2*w0.sum()*dx)
        data.update(dos_edges_THz=edges,dos_frequency_THz=(edges[1:]+edges[:-1])/2,dos_BvK=dos(f0),dos_BvK_plus=np.mean([dos(f) for f in spectra],axis=0))
    if args.band:
        q,b,d=model.dispersion(mean); data.update(band_qpoints=q,band_frequencies_BvK_THz=b,band_distances=d,band_labels=np.array([['G','X'],['X','M'],['M','G'],['G','R'],['R','X'],['M','R']]))
    fd,tmp=tempfile.mkstemp(dir=path,suffix='.npz'); os.close(fd)
    try:
        np.savez_compressed(tmp,**data)
        with np.load(tmp,allow_pickle=False) as z: np.testing.assert_array_equal(z['Svib_kB_atom'],data['Svib_kB_atom'])
        os.replace(tmp,out)
    finally: Path(tmp).unlink(missing_ok=True)
    print(f'{path.name}: {count} frames; S_BvK={base["Svib_kB_atom"]:.8f}, S_BvK+={data["Svib_kB_atom_BvK_plus"]:.8f}; {time.perf_counter()-start:.2f} s',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('ids',nargs='+'); p.add_argument('--overwrite',action='store_true'); p.add_argument('--mass-model',choices=['pristine','virtual_crystal'],default='pristine'); p.add_argument('--supercell',type=int,default=4); p.add_argument('--mesh',nargs=3,type=int,default=[20]*3); p.add_argument('--start-ps',type=float,default=100.); p.add_argument('--interval-ps',type=float); p.add_argument('--frequency-tol',type=float,default=1e-4); p.add_argument('--band',action='store_true'); p.add_argument('--dos',action='store_true'); p.add_argument('--dos-bin',type=float,default=.025); p.add_argument('--save-mesh',action='store_true'); args=p.parse_args()
    if args.dos_bin<=0 or (args.interval_ps is not None and args.interval_ps<=0): p.error('Intervals must be positive')
    sims=[]
    for name in args.ids:
        if re.fullmatch(r'simulation\d+',name): sims.append(name)
        elif re.fullmatch(r'experiment\d+',name): sims.extend(re.findall(r'\bsimulation\d+\b',(ROOT/'experiments'/name).read_text()))
        else: p.error('Expected experiment or simulation ID')
    if not sims: p.error('No simulation IDs found')
    for sim in dict.fromkeys(sims): process(ROOT/'simulations'/sim,args)
