"""Run from repo root. One NPZ per simulation; raw or archived dumps."""
import gzip, argparse, json, re, tarfile, io, os, tempfile
from pathlib import Path
import numpy as np
from models.HELD import HELD, VacancyHELD, LABELS, SM
ROOT=Path(__file__).resolve().parent

def atoms(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as f: lines=f.read().splitlines()
    start=next(i for i,l in enumerate(lines) if l.split('#')[0].strip()=='Atoms')
    rows=[]
    for l in lines[start+1:]:
        t=l.split('#')[0].split()
        if not t:
            if rows: break
            continue
        if not t[0].isdigit(): break
        rows.append([float(x) for x in t[:5]])
    d=np.array(rows); d=d[np.argsort(d[:,0])]; ids=d[:,0].astype(int); types=d[:,1].astype(int); xyz=d[:,2:5]
    return ids,types,xyz

def reference(path,a,L):
    ids,types,xyz=atoms(path)
    grid=np.rint(2*xyz/a).astype(int); sub=grid[:,0]%2; n=round(L/a)
    if len(ids)>2*n**3 or len(np.unique(ids))!=len(ids) or not np.allclose(2*xyz/a,grid,atol=1e-6,rtol=0) or not np.all(grid%2==sub[:,None]) or not np.isin(types,[1,2]).all() or len(np.unique(grid%(2*n),axis=0))!=len(ids): raise ValueError('Expected valid occupied B2 sites')
    return ids,types,xyz,sub

def dump(f,ids,types,L):
    def line(): return f.readline().strip()
    if line()!='ITEM: TIMESTEP': raise ValueError('Bad dump')
    step=int(line()); assert line()=='ITEM: NUMBER OF ATOMS'; n=int(line()); assert n==len(ids)
    header=line(); assert header=='ITEM: BOX BOUNDS pp pp pp'
    bounds=np.array([list(map(float,line().split())) for _ in range(3)]); assert np.allclose(bounds[:,1]-bounds[:,0],L)
    cols=line().split(); assert cols[:2]==['ITEM:','ATOMS']; cols=cols[2:]
    d=np.loadtxt(f,max_rows=n,ndmin=2); assert d.shape==(n,len(cols)) and np.isfinite(d).all()
    d=d[np.argsort(d[:,cols.index('id')])]; assert np.array_equal(d[:,cols.index('id')],ids) and np.array_equal(d[:,cols.index('type')],types)
    return step,d[:,[cols.index(c) for c in ('x','y','z')]],d[:,[cols.index(c) for c in ('fx','fy','fz')]]

def frames(path,ids,types,L):
    files=sorted(path.glob('dump.NiTi.*'),key=lambda p:int(p.suffix[1:])); archive=path/'trajectory.tar.gz'
    if files and archive.exists(): raise ValueError('Both raw and archived dumps present')
    if files:
        for p in files:
            with p.open() as f: yield dump(f,ids,types,L)
    else:
        with tarfile.open(archive,'r|gz') as tar:
            for m in tar:
                if m.isfile() and re.fullmatch(r'dump\.NiTi\.\d+',Path(m.name).name):
                    with io.TextIOWrapper(tar.extractfile(m)) as f: yield dump(f,ids,types,L)

def process(path,args):
    p=json.loads((path/'simulation_parameters.json').read_text()); a=float(p['lattice_parameter']); L=a*int(p['system_size']); dt=float(p['timestep']); interval=int(p['dumpstep']); expected=np.arange(0,int(p['ntimesteps'])+1,interval)
    out=path/'held.npz'
    ids,types,xyz,sub=reference(path/'atoms_positions.data',a,L)
    n=int(p['system_size']); N=2*n**3
    vacancy=len(ids)<N
    method='local_asr_exact' if vacancy else 'legacy_pinv_asr_postcorrection'
    kind=args.reference_model
    if kind=='auto': kind='thermal_mean' if vacancy or np.any(types!=sub+1) else 'ideal'
    if vacancy and kind!='thermal_mean': raise ValueError("Vacancy production requires thermal_mean")
    settings=json.dumps(dict(reference_model=kind,start_ps=args.start_ps,reference_interval_ps=args.reference_interval_ps,fit_interval_ps=args.fit_interval_ps),sort_keys=True)
    if vacancy:
        settings=json.dumps(dict(json.loads(settings),method=method),sort_keys=True)
    if out.exists() and not args.overwrite:
        with np.load(out,allow_pickle=False) as z:
            if 'settings' in z and str(z['settings'])==settings: print('Exists:',out); return
        raise ValueError(f'{out}: legacy or different settings; use --overwrite')
    def aligned(pos):
        u=pos-xyz; u-=L*np.rint(u/L); return u-u.mean(axis=0)
    def select(steps,spacing):
        t=steps*dt; mask=t>=args.start_ps-1e-8
        if spacing is not None:
            x=(t-args.start_ps)/spacing; mask &= np.isclose(x,np.rint(x),atol=1e-8,rtol=0)
        return steps[mask]
    refsteps=select(expected,args.reference_interval_ps); fitsteps=select(expected,args.fit_interval_ps)
    if not len(refsteps) or not len(fitsteps): raise ValueError('No selected frames')
    total=np.zeros_like(xyz); squares=0.; seen=set(); refset=set(refsteps)
    for step,pos,force in frames(path,ids,types,L):
        if step in seen: raise ValueError('Duplicate frame')
        seen.add(step)
        if step in refset:
            u=aligned(pos); total+=u; squares+=np.mean(np.sum(u*u,axis=1))
    np.testing.assert_array_equal(sorted(seen),expected)
    mean=total/len(refsteps); thermal_var=max(0.,squares/len(refsteps)-np.mean(np.sum(mean*mean,axis=1)))
    ref=np.zeros_like(xyz)
    if kind=='thermal_mean': ref=mean
    elif kind=='relaxed':
        rp=path/'minimized_structure.data'
        if not rp.exists(): rp=path/'minimized_structure.data.gz'
        ri,rt,r=atoms(rp); np.testing.assert_array_equal(ri,ids); np.testing.assert_array_equal(rt,types); ref=aligned(r)
    if vacancy:
        cells=np.indices((n,n,n)).reshape(3,-1).T
        sites=(2*cells[:,None,:]+np.array([[0,0,0],[1,1,1]])).reshape(-1,3)
        lookup={tuple(g):i for i,g in enumerate(sites)}
        idx=np.array([lookup[tuple(g%(2*n))] for g in np.rint(2*xyz/a).astype(int)])
        occupied=np.zeros(N,bool); occupied[idx]=True
        vacancy_type = int(p['atom_type_to_remove'])
        if vacancy_type not in (1, 2):
            raise ValueError('Invalid vacancy species')

        missing_sublattice = sites[~occupied,0] % 2

        if not np.all(missing_sublattice == vacancy_type - 1):
            raise ValueError('Vacancies on unexpected sublattice')

        if not np.array_equal(types, sub + 1):
            raise ValueError('Combined vacancies and antisites not validated')
        model=VacancyHELD(sites*a/2,a,L,sites[:,0]%2,idx,ref)
        for k in range(3):
            u=np.zeros_like(xyz); u[:,k]=1
            np.testing.assert_allclose(model.matrix_displacements(u),0,atol=1e-12)
    else:
        model=HELD(xyz,a,L,sub,reference_positions=xyz+ref,align=True)
    records={}; fitset=set(fitsteps)
    for step,pos,force in frames(path,ids,types,L):
        if step not in fitset: continue
        if step in records: raise ValueError('Duplicate frame')
        records[step]=model.fit(pos,force)
    np.testing.assert_array_equal(sorted(records),fitsteps)
    phi=np.stack([records[s][0] for s in fitsteps],axis=1); rmse=np.array([records[s][1] for s in fitsteps]); np.testing.assert_allclose(SM@phi,0,atol=1e-8,rtol=0)
    static_var=np.mean(np.sum(mean*mean,axis=1))
    data=dict(Step=fitsteps,time_ps=fitsteps*dt,phi_steps=phi,labels=np.array(LABELS),force_rmse_eV_A=rmse,a_A=a,temperature_K=float(p['temperature']),system_size=int(p['system_size']),fit_valid=np.ones(len(fitsteps),bool),fit_rank=np.full(len(fitsteps),20 if vacancy else 22),schema_version=3,units='eV/A^2',method=method,settings=settings,reference_model=kind,ideal_positions=xyz,reference_positions=xyz+ref,static_displacements=mean,sublattice=sub,atom_types=types,atom_ids=ids,reference_steps=refsteps,static_rms=np.sqrt(static_var),thermal_rms=np.sqrt(thermal_var),eta=static_var/thermal_var if thermal_var>0 else np.nan)
    data.update(N_sites=N,N_occupied=len(ids),vacancy_fraction=1-len(ids)/N)
    if vacancy:
        data.update(schema_version=4,occupied=occupied,atom_site_indices=idx,full_ideal_positions=sites*a/2)
    fd,tmp=tempfile.mkstemp(dir=path,suffix='.npz'); os.close(fd)
    try:
        np.savez_compressed(tmp,**data)
        with np.load(tmp,allow_pickle=False) as z: np.testing.assert_array_equal(z['phi_steps'],phi)
        os.replace(tmp,out)
    finally: Path(tmp).unlink(missing_ok=True)
    print(path.name,kind,phi.shape,'RMSE',rmse.mean(),'static RMS',data['static_rms'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('ids',nargs='+'); parser.add_argument('--overwrite',action='store_true'); parser.add_argument('--reference-model',choices=['auto','ideal','relaxed','thermal_mean'],default='auto'); parser.add_argument('--start-ps',type=float,default=100.); parser.add_argument('--reference-interval-ps',type=float); parser.add_argument('--fit-interval-ps',type=float); args=parser.parse_args()
    if args.start_ps<0 or any(x is not None and x<=0 for x in (args.reference_interval_ps,args.fit_interval_ps)): parser.error('Invalid sampling settings')
    sims=[]
    for name in args.ids:
        if re.fullmatch(r'simulation\d+',name): sims.append(name)
        elif re.fullmatch(r'experiment\d+',name): sims.extend(re.findall(r'\bsimulation\d+\b',(ROOT/'experiments'/name).read_text()))
        else: parser.error('Expected experiment or simulation ID')
    if not sims: parser.error('No simulation IDs found')
    for sim in dict.fromkeys(sims): process(ROOT/'simulations'/sim,args)
