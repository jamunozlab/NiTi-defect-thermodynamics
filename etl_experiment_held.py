"""Run from repo root. One NPZ per simulation; raw or archived dumps."""
import argparse, json, re, tarfile, io, os, tempfile
from pathlib import Path
import numpy as np
from models.HELD import HELD, LABELS, SM
ROOT=Path(__file__).resolve().parent

def reference(path,a,L):
    lines=path.read_text().splitlines(); start=next(i for i,l in enumerate(lines) if l.split('#')[0].strip()=='Atoms')
    rows=[]
    for l in lines[start+1:]:
        t=l.split('#')[0].split()
        if not t:
            if rows: break
            continue
        if not t[0].isdigit(): break
        rows.append([float(x) for x in t[:5]])
    d=np.array(rows); d=d[np.argsort(d[:,0])]; ids=d[:,0].astype(int); types=d[:,1].astype(int); xyz=d[:,2:5]
    grid=np.rint(2*xyz/a).astype(int); sub=grid[:,0]%2
    if len(d)!=2*round(L/a)**3 or len(np.unique(ids))!=len(ids) or not np.allclose(2*xyz/a,grid,atol=1e-6,rtol=0) or not np.all(grid%2==sub[:,None]) or not np.array_equal(types,sub+1): raise ValueError('Only pristine equiatomic B2 supported')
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

def process(path,overwrite=False):
    p=json.loads((path/'simulation_parameters.json').read_text()); a=float(p['lattice_parameter']); L=a*int(p['system_size']); dt=float(p['timestep']); interval=int(p['dumpstep']); expected=np.arange(0,int(p['ntimesteps'])+1,interval)
    out=path/'held.npz'
    if out.exists() and not overwrite: print('Exists (use --overwrite to recompute):',out); return
    ids,types,xyz,sub=reference(path/'atoms_positions.data',a,L); model=HELD(xyz.copy(),a,L,sub)
    records={}
    ranks={}
    for step,pos,force in frames(path,ids,types,L):
        if step in records: raise ValueError(f'Duplicate step {step}')
        u = pos - model.ideal
        u -= L * np.rint(u / L)
        rms = np.sqrt(np.mean(u**2))
        if len(records) < 3 or step == expected[-1]:
            print(f"{path.name}: step={step}, time={step*dt:.3f} ps, RMS displacement={rms:.8e} A, shared memory={np.shares_memory(pos, model.ideal)}", flush=True)
            print("Reference positions:\n", model.ideal[:5], flush=True)
            print("Instantaneous positions:\n", pos[:5], flush=True)
            print("Instantaneous forces:\n", force[:5], flush=True)
        try:
            records[step] = model.fit(pos, force)
            ranks[step] = 22
        except ValueError as exc:
            U = model.matrix(pos)
            A = np.vstack((U, SM))
            rank = np.linalg.matrix_rank(A)
            if (step == 0 and rank < 22 and rms < 1e-8
                    and np.max(np.abs(force)) < 1e-8):
                records[step] = (np.full(22, np.nan), np.nan)
                ranks[step] = rank
                print(f"{path.name}: initial equilibrium frame retained as invalid (rank={rank})", flush=True)
                continue
            print(f"FIT FAILED: {path.name}, step={step}, time={step*dt:.3f} ps: {exc}", flush=True)
            print(f"Rank U={np.linalg.matrix_rank(U)}, rank A={np.linalg.matrix_rank(A)}", flush=True)
            print(f"Max displacement={np.max(np.abs(u)):.8e} A, RMS displacement={rms:.8e} A, max force={np.max(np.abs(force)):.8e} eV/A", flush=True)
            print("Reference positions:\n", model.ideal[:5], flush=True)
            print("Instantaneous positions:\n", pos[:5], flush=True)
            print("Instantaneous forces:\n", force[:5], flush=True)
            raise
    steps=np.array(sorted(records)); np.testing.assert_array_equal(steps,expected)
    phi=np.stack([records[s][0] for s in steps],axis=1); rmse=np.array([records[s][1] for s in steps]); fit_rank=np.array([ranks[s] for s in steps]); fit_valid=fit_rank==22
    if not fit_valid.any(): raise ValueError('No valid HELD fits')
    assert np.isfinite(phi[:,fit_valid]).all() and np.isfinite(rmse[fit_valid]).all() and np.max(abs(SM@phi[:,fit_valid]))<1e-8
    fd,tmp=tempfile.mkstemp(dir=path,suffix='.npz'); os.close(fd)
    try:
        np.savez_compressed(tmp,Step=steps,time_ps=steps*dt,phi_steps=phi,labels=np.array(LABELS),force_rmse_eV_A=rmse,a_A=a,temperature_K=float(p['temperature']),system_size=int(p['system_size']),fit_valid=fit_valid,fit_rank=fit_rank,schema_version=2,units='eV/A^2',method='legacy_pinv_asr_postcorrection')
        with np.load(tmp,allow_pickle=False) as z: np.testing.assert_array_equal(z['phi_steps'],phi)
        os.replace(tmp,out)
    finally: Path(tmp).unlink(missing_ok=True)
    print(out,phi.shape,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('ids',nargs='+'); parser.add_argument('--overwrite',action='store_true'); args=parser.parse_args()
    sims=[]
    for name in args.ids:
        if re.fullmatch(r'simulation\d+',name): sims.append(name)
        elif re.fullmatch(r'experiment\d+',name): sims.extend(re.findall(r'\bsimulation\d+\b',(ROOT/'experiments'/name).read_text()))
        else: parser.error('Expected experiment or simulation ID')
    if not sims: parser.error('No simulation IDs found')
    for sim in dict.fromkeys(sims): process(ROOT/'simulations'/sim,args.overwrite)
