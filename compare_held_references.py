"""Compare reference positions without overwriting production ETL outputs."""
import argparse, json, gzip, tempfile
from pathlib import Path
import numpy as np
from etl_experiment_held import frames
from models.HELD import HELD, LABELS, SM
from models.BvK import BvK

def atoms(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as f: lines=f.readlines()
    start=next(i for i,l in enumerate(lines) if l.split('#')[0].strip()=='Atoms')
    rows=[]
    for l in lines[start+1:]:
        t=l.split('#')[0].split()
        if not t:
            if rows: break
            continue
        if not t[0].isdigit(): break
        rows.append(list(map(float,t[:5])))
    d=np.asarray(rows); d=d[np.argsort(d[:,0])]
    return d[:,0].astype(int),d[:,1].astype(int),d[:,2:5]

def mic(u,L): return u-L*np.rint(u/L)

def run(path,args):
    p=json.loads((path/'simulation_parameters.json').read_text()); a=float(p['lattice_parameter']); n=int(p['system_size']); L=n*a; T=float(p['temperature']); dt=float(p['timestep'])
    ids,types,ideal=atoms(path/'atoms_positions.data'); grid=np.rint(2*ideal/a).astype(int); sub=grid[:,0]%2
    assert len(ids)==2*n**3 and len(np.unique(ids))==len(ids) and np.allclose(2*ideal/a,grid,atol=1e-6,rtol=0) and np.all(grid%2==sub[:,None]) and np.isin(types,[1,2]).all()
    assert len(np.unique(grid%(2*n),axis=0))==len(ids)
    relaxed_path=path/'minimized_structure.data'
    if not relaxed_path.exists(): relaxed_path=path/'minimized_structure.data.gz'
    ri,rt,relaxed=atoms(relaxed_path); np.testing.assert_array_equal(ri,ids); np.testing.assert_array_equal(rt,types)
    # Remove arbitrary uniform translation; ASR makes this immaterial for the exact constrained model.
    def aligned(pos):
        u=mic(pos-ideal,L); return u-u.mean(axis=0)
    expected=np.arange(0,int(p['ntimesteps'])+1,int(p['dumpstep'])); expected=expected[expected*dt>=args.start_ps-1e-8]
    total=np.zeros_like(ideal); seen=set()
    for step,pos,force in frames(path,ids,types,L):
        if step*dt<args.start_ps-1e-8: continue
        if step in seen: raise ValueError('Duplicate frame')
        seen.add(step); total+=aligned(pos)
    np.testing.assert_array_equal(sorted(seen),expected)
    refs=np.stack([np.zeros_like(ideal),aligned(relaxed),total/len(seen)])
    geom=HELD(ideal,a,L,sub); names=['ideal','relaxed','thermal_mean']; records={}; defect=types!=sub+1
    # First-shell neighbors of antisites, excluding antisites themselves.
    near=np.zeros(len(ids),bool)
    for k in np.flatnonzero(defect): near |= np.isclose(np.linalg.norm(mic(ideal-ideal[k],L),axis=1),np.sqrt(3)*a/2,atol=1e-7,rtol=0)
    groups=[np.ones(len(ids),bool),defect,near&~defect,~(near|defect)]
    for step,pos,force in frames(path,ids,types,L):
        if step*dt<args.start_ps-1e-8: continue
        if step in records: raise ValueError('Duplicate frame')
        u=aligned(pos); row=[]
        for ref in refs:
            # Reuse identical geometry, shift only the input to the displacement calculation.
            shifted=ideal+mic(u-ref,L); phi,rmse=geom.fit(shifted,force)
            residual=(geom.matrix(shifted)@phi).reshape(-1,3)+force
            row.append((phi,[np.sqrt(np.mean(residual[g]**2)) if g.any() else np.nan for g in groups]))
        records[step]=row
    np.testing.assert_array_equal(sorted(records),expected)
    phi=np.array([[records[s][m][0] for s in expected] for m in range(3)])
    rmse=np.array([[records[s][m][1] for s in expected] for m in range(3)])
    model=BvK(a,4,args.mesh); data=dict(models=names,labels=LABELS,Step=expected,time_ps=expected*dt,phi_steps=phi,force_rmse=rmse,rmse_groups=['all','antisite','first_neighbor','other'],reference_displacements=refs,atom_ids=ids,atom_types=types,sublattice=sub,a_A=a,temperature_K=T)
    for m,name in enumerate(names):
        mean=phi[m].mean(axis=0); base,f,w,q=model.evaluate(mean,T); series={k:[] for k in base}; spectra=[]
        for v in phi[m]:
            stats,ff,ww,qq=model.evaluate(v,T); np.testing.assert_array_equal(w,ww); np.testing.assert_allclose(q,qq,atol=1e-12,rtol=0)
            for k in series: series[k].append(stats[k])
            spectra.append(ff)
        _,band,_=model.dispersion(mean); data[name+'_band']=band
        spectra=np.asarray(spectra); dx=.025; edges=np.arange(np.floor(min(f.min(),spectra.min())/dx)-1,np.ceil(max(f.max(),spectra.max())/dx)+2)*dx
        def dos(v): return np.histogram(v.ravel(),edges,weights=np.broadcast_to(w[:,None],v.shape).ravel())[0]/(2*w.sum()*dx)
        data[name+'_dos_frequency']=(edges[1:]+edges[:-1])/2; data[name+'_dos_BvK']=dos(f); data[name+'_dos_BvK_plus']=np.mean([dos(v) for v in spectra],axis=0)
        for k in series: data[name+'_'+k+'_BvK']=base[k]; data[name+'_'+k+'_series']=np.asarray(series[k])
        print(path.name,name,'RMSE',rmse[m,:,0].mean(),'S_BvK',base['Svib_kB_atom'],'S_BvK+',np.mean(series['Svib_kB_atom']),'M minimum THz',band[1,-1].min(),flush=True)
    out=path/'held_reference_comparison.npz'; np.savez_compressed(out,**data); print(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('ids',nargs='+'); parser.add_argument('--start-ps',type=float,default=100.); parser.add_argument('--mesh',type=int,nargs=3,default=[20]*3); args=parser.parse_args()
    for sim in args.ids: run(Path('simulations')/sim,args)
