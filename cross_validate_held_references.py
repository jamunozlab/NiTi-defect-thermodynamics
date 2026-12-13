"""Temporal cross-validation of HELD displacement references. Run from repo root."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from compare_held_references import atoms, mic
from etl_experiment_held import frames
from models.HELD import HELD
from models.BvK import BvK

NAMES=['ideal','relaxed','thermal_full','thermal_same','thermal_opposite']
def run(path,start,mesh):
    p=json.loads((path/'simulation_parameters.json').read_text())
    a=float(p['lattice_parameter']); n=int(p['system_size']); L=n*a; T=float(p['temperature']); dt=float(p['timestep'])
    ids,types,ideal=atoms(path/'atoms_positions.data'); grid=np.rint(2*ideal/a).astype(int); sub=grid[:,0]%2
    assert len(ids)==2*n**3 and len(np.unique(ids))==len(ids) and np.allclose(2*ideal/a,grid,atol=1e-6,rtol=0) and np.all(grid%2==sub[:,None]) and len(np.unique(grid%(2*n),axis=0))==len(ids)
    rp=path/'minimized_structure.data'
    if not rp.exists(): rp=path/'minimized_structure.data.gz'
    ri,rt,relaxed=atoms(rp); np.testing.assert_array_equal(ri,ids); np.testing.assert_array_equal(rt,types)
    def aligned(pos):
        u=mic(pos-ideal,L); return u-u.mean(axis=0)
    steps=np.arange(0,int(p['ntimesteps'])+1,int(p['dumpstep'])); steps=steps[steps*dt>=start-1e-8]
    assert len(steps)>=4
    halves=np.arange(len(steps))>=len(steps)//2; lookup={int(s):i for i,s in enumerate(steps)}
    sums=np.zeros((2,*ideal.shape)); counts=np.zeros(2,int); seen=set()
    # Prefix means quantify convergence of the static reference.
    for step,pos,force in frames(path,ids,types,L):
        if step not in lookup: continue
        if step in seen: raise ValueError('Duplicate frame')
        seen.add(step); h=int(halves[lookup[step]]); sums[h]+=aligned(pos); counts[h]+=1
    np.testing.assert_array_equal(sorted(seen),steps)
    refs=sums/counts[:,None,None]; full=sums.sum(axis=0)/counts.sum()
    geom=HELD(ideal,a,L,sub); bvk=BvK(a,4,mesh)
    defect=types!=sub+1; near=np.zeros(len(ids),bool)
    for k in np.flatnonzero(defect): near |= np.isclose(np.linalg.norm(mic(ideal-ideal[k],L),axis=1),np.sqrt(3)*a/2,atol=1e-7,rtol=0)
    groups=[np.ones(len(ids),bool),defect,near&~defect,~(near|defect)]
    phi=np.empty((5,len(steps),22)); mse=np.full((5,len(steps),4),np.nan); entropy=np.empty((5,len(steps))); imaginary=np.empty_like(entropy); seen=set(); thermal_ss=0.
    # Use chronological prefix means even if archive members are unordered: accumulate by fixed chronological blocks.
    checkpoints=np.unique(np.r_[np.arange(25,len(steps),25),len(steps)]); block_sums=np.zeros((len(checkpoints),*ideal.shape)); block_counts=np.zeros(len(checkpoints),int)
    for step,pos,force in frames(path,ids,types,L):
        if step not in lookup: continue
        if step in seen: raise ValueError('Duplicate frame')
        seen.add(step); i=lookup[step]; h=int(halves[i]); u=aligned(pos); thermal_ss+=np.sum((u-full)**2)
        j=np.searchsorted(checkpoints,i+1); block_sums[j]+=u; block_counts[j]+=1
        for m,ref in enumerate([np.zeros_like(ideal),aligned(relaxed),full,refs[h],refs[1-h]]):
            shifted=ideal+mic(u-ref,L); v,_=geom.fit(shifted,force); phi[m,i]=v
            residual=(geom.matrix(shifted)@v).reshape(-1,3)+force
            for g,mask in enumerate(groups):
                if mask.any(): mse[m,i,g]=np.mean(residual[mask]**2)
            stats,*_=bvk.evaluate(v,T); entropy[m,i]=stats['Svib_kB_atom']; imaginary[m,i]=stats['imaginary_fraction']
    np.testing.assert_array_equal(sorted(seen),steps)
    rows=[]
    for m,name in enumerate(NAMES):
        for fold,mask in [('A',~halves),('B',halves),('all',np.ones(len(steps),bool))]:
            mean=phi[m,mask].mean(axis=0); stats,*_=bvk.evaluate(mean,T); _,band,_=bvk.dispersion(mean)
            row=dict(simulation=path.name,T=T,c_Ni=np.mean(types==1),model=name,fold=fold,N=int(mask.sum()),RMSE=np.sqrt(mse[m,mask,0]).mean(),pooled_RMSE=np.sqrt(mse[m,mask,0].mean()),S_BvK=stats['Svib_kB_atom'],S_BvK_plus=entropy[m,mask].mean(),nu_M=band[1,-1].min(),imaginary_fraction=imaginary[m,mask].mean())
            for g,label in enumerate(['all','antisite','first_neighbor','other']):
                row['RMSE_'+label]=np.sqrt(mse[m,mask,g]).mean() if groups[g].any() else np.nan
            rows.append(row)
    cumulative=np.cumsum(block_sums,axis=0)/np.cumsum(block_counts)[:,None,None]
    rms=lambda x: np.sqrt(np.mean(np.sum(x*x,axis=-1),axis=-1))
    np.savez_compressed(path/'held_reference_cv.npz',models=NAMES,Step=steps,time_ps=steps*dt,half=halves.astype(int),phi_steps=phi,force_mse=mse,Svib=entropy,imaginary_fraction=imaginary,reference_A=refs[0],reference_B=refs[1],reference_full=full,ideal_positions=ideal,atom_types=types,atom_ids=ids,checkpoints=checkpoints,checkpoint_time_ps=steps[checkpoints-1]*dt,static_rms_prefix=rms(cumulative),prefix_to_full_rms=rms(cumulative-full),static_rms=rms(full),half_difference_rms=rms(refs[0]-refs[1]),eta=np.sum(full**2)/(thermal_ss/len(steps)))
    print(path.name,'static RMS',rms(full),'A-B RMS',rms(refs[0]-refs[1]),flush=True)
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('ids',nargs='+'); parser.add_argument('--start-ps',type=float,default=100.); parser.add_argument('--mesh',type=int,nargs=3,default=[20]*3); args=parser.parse_args()
    out=Path('analysis_HELD/reference_cv'); out.mkdir(parents=True,exist_ok=True); rows=[]
    for sim in args.ids:
        rows.extend(run(Path('simulations')/sim,args.start_ps,args.mesh)); df=pd.DataFrame(rows); df.to_csv(out/'summary.csv',index=False); print(df[df.fold=='all'].to_string(index=False),flush=True)
