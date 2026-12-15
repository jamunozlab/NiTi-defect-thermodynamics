"""Compare vacancy HELD models without changing production ETL outputs."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from models.HELD import HELD, LABELS, SM
from models.BvK import BvK
from etl_experiment_held import atoms, frames

NAMES=['ideal_bulk_legacy','thermal_bulk_legacy','thermal_bulk_exact','thermal_local_exact']
C=np.vstack((-SM[:,2:],np.eye(20)))

def mic(u,L): return u-L*np.rint(u/L)

def run(path,args):
    p=json.loads((path/'simulation_parameters.json').read_text())
    a=float(p['lattice_parameter']); n=int(p['system_size']); L=n*a
    T=float(p['temperature']); dt=float(p['timestep'])
    ids,types,xyz=atoms(path/'atoms_positions.data')
    grid=np.rint(2*xyz/a).astype(int)
    np.testing.assert_allclose(2*xyz/a,grid,atol=1e-6,rtol=0)
    cells=np.indices((n,n,n)).reshape(3,-1).T
    sites=(2*cells[:,None,:]+np.array([[0,0,0],[1,1,1]])).reshape(-1,3)
    ideal=sites*a/2; sub=sites[:,0]%2; N=len(sites)
    lookup={tuple(g):i for i,g in enumerate(sites)}
    idx=np.array([lookup[tuple(g%(2*n))] for g in grid])
    assert len(set(idx))==len(ids) and len(set(ids))==len(ids)
    assert np.array_equal(types,sub[idx]+1), 'Expected no antisites'
    occupied=np.zeros(N,bool); occupied[idx]=True
    assert np.all(sub[~occupied]==0), 'Expected Ni vacancies only'
    geom=HELD(ideal,a,L,sub)
    # Preserve atom-ID order in the regression rows.
    rows=(3*idx[:,None]+np.arange(3)).ravel()
    terms=[]
    for r,j,y,c,s in geom.terms:
        keep=occupied[r//3]&occupied[j]
        terms.append(tuple(
            np.broadcast_to(v, keep.shape)[keep]
            for v in (r, j, y, c, s)
        ))
    def matrices(u):
        full=np.zeros((N,3)); full[idx]=u
        U=np.zeros((3*N,22)); D=np.zeros((3*N,20))
        for r,j,y,c,s in terms:
            np.add.at(U,(r,c),s*full[j,y])
            k=c>=2
            np.add.at(D,(r[k],c[k]-2),s[k]*(full[j[k],y[k]]-full[r[k]//3,y[k]]))
        return U[rows],D[rows]
    def aligned(pos):
        u=mic(pos-xyz,L); return u-u.mean(axis=0)
    expected=np.arange(0,int(p['ntimesteps'])+1,int(p['dumpstep']))
    expected=expected[expected*dt>=args.start_ps-1e-8]
    assert len(expected)>0
    wanted=set(expected); seen=set(); total=np.zeros_like(xyz); sq=0.
    for step,pos,f in frames(path,ids,types,L):
        if step not in wanted: continue
        assert step not in seen; seen.add(step)
        u=aligned(pos); total+=u; sq+=np.mean(np.sum(u*u,axis=1))
    assert seen==wanted, 'Missing production frames'
    ref=total/len(seen); static=np.mean(np.sum(ref*ref,axis=1)); thermal=max(0.,sq/len(seen)-static)
    near1=np.zeros(len(idx),bool); near2=near1.copy()
    for v in ideal[~occupied]:
        d=np.linalg.norm(mic(ideal[idx]-v,L),axis=1)
        near1 |= np.isclose(d,np.sqrt(3)*a/2,atol=1e-7,rtol=0)
        near2 |= np.isclose(d,a,atol=1e-7,rtol=0)
    near2 &= ~near1
    groups=[np.ones(len(idx),bool),near1,near2,~(near1|near2)]
    records={}
    for step,pos,f in frames(path,ids,types,L):
        if step not in wanted: continue
        assert step not in records
        u=aligned(pos); U0,_=matrices(u); U,D=matrices(mic(u-ref,L)); b=-f.ravel()
        result=[]
        for m,X in enumerate([U0,U,U@C,D]):
            if m<2:
                A=np.vstack((X,SM)); target=np.r_[b,0.,0.]
                assert np.linalg.matrix_rank(A)==22
                phi=np.linalg.pinv(A)@target; phi[:2]=-SM[:,2:]@phi[2:]
                residual=X@phi-b
            else:
                beta,_,rank,_=np.linalg.lstsq(X,b,rcond=None)
                assert rank==20
                phi=C@beta; residual=X@beta-b
            np.testing.assert_allclose(SM@phi,0,atol=1e-8,rtol=0)
            err=residual.reshape(-1,3)
            rmse=[np.sqrt(np.mean(err[g]**2)) if g.any() else np.nan for g in groups]
            result.append((phi,rmse))
        records[step]=result
    assert set(records)==wanted
    phi=np.array([[records[s][m][0] for s in expected] for m in range(4)])
    rmse=np.array([[records[s][m][1] for s in expected] for m in range(4)])
    # Translation response of each fitted operator: three Cartesian translations.
    response=np.zeros((3,3*len(idx),22)); local_response=np.zeros((3,3*len(idx),20))
    for k in range(3):
        u=np.zeros_like(xyz); u[:,k]=1.; response[k],local_response[k]=matrices(u)
    np.testing.assert_allclose(local_response,0,atol=1e-12)
    model=BvK(a,4,args.mesh,masses=(58.690,47.880))
    data=dict(models=NAMES,labels=LABELS,Step=expected,time_ps=expected*dt,phi_steps=phi,force_rmse=rmse,rmse_groups=['all','first_neighbor','second_neighbor_only','other'],group_counts=[g.sum() for g in groups],ideal_positions=ideal,occupied=occupied,atom_site_indices=idx,atom_ids=ids,atom_types=types,sublattice=sub,reference_displacements=ref,static_rms=np.sqrt(static),thermal_rms=np.sqrt(thermal),eta=static/thermal if thermal else np.nan,a_A=a,temperature_K=T)
    summary=[]
    for m,name in enumerate(NAMES):
        mean=phi[m].mean(axis=0); base,f,w,q=model.evaluate(mean,T); series={k:[] for k in base}; spectra=[]
        for v in phi[m]:
            stats,ff,ww,qq=model.evaluate(v,T)
            np.testing.assert_array_equal(w,ww); np.testing.assert_allclose(q,qq,atol=1e-12,rtol=0)
            for k in series: series[k].append(stats[k])
            spectra.append(ff)
        qband,band,dist=model.dispersion(mean)
        data[name+'_band']=band; data[name+'_band_qpoints']=qband; data[name+'_band_distances']=dist
        spectra=np.asarray(spectra); dx=.025
        edges=np.arange(np.floor(min(f.min(),spectra.min())/dx)-1,np.ceil(max(f.max(),spectra.max())/dx)+2)*dx
        def dos(v): return np.histogram(v.ravel(),edges,weights=np.broadcast_to(w[:,None],v.shape).ravel())[0]/(2*w.sum()*dx)
        data[name+'_dos_frequency']=(edges[1:]+edges[:-1])/2
        data[name+'_dos_BvK']=dos(f); data[name+'_dos_BvK_plus']=np.mean([dos(v) for v in spectra],axis=0)
        for k in series: data[name+'_'+k+'_BvK']=base[k]; data[name+'_'+k+'_series']=np.asarray(series[k])
        S=float(np.mean(series['Svib_kB_atom'])); fraction=len(idx)/N
        trans=0. if m==3 else float(np.max(np.abs(response@mean)))
        row=dict(simulation=path.name,T=T,a=a,c_V=1-fraction,model=name,N_frames=len(expected),S_BvK=base['Svib_kB_atom'],S_BvK_plus=S,S_BvK_plus_per_site=fraction*S,delta_S=S-base['Svib_kB_atom'],S_std=np.std(series['Svib_kB_atom'],ddof=1),nu_M=band[1,-1].min(),imaginary_fraction=np.mean(series['imaginary_fraction']),excluded_fraction=np.mean(series['excluded_fraction']),translation_response_eV_A2=trans,static_rms=np.sqrt(static),thermal_rms=np.sqrt(thermal),eta=data['eta'])
        row.update({'RMSE_'+g:float(rmse[m,:,i].mean()) for i,g in enumerate(data['rmse_groups'])})
        summary.append(row); print(row,flush=True)
    np.savez_compressed(path/'held_vacancy_comparison.npz',**data)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids',nargs='+'); parser.add_argument('--start-ps',type=float,default=100.); parser.add_argument('--mesh',type=int,nargs=3,default=[20]*3)
    args=parser.parse_args(); out=Path('analysis_HELD/vacancy_comparison'); out.mkdir(parents=True,exist_ok=True)
    records=[]
    for sim in args.ids:
        records.extend(run(Path('simulations')/sim,args))
        pd.DataFrame(records).to_csv(out/'summary.csv',index=False)
