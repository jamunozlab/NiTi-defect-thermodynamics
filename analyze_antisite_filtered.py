"""Analyze extracted Zenodo thermodynamics archives; run in NiTi repository."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.integrate import quad
from scipy.constants import hbar,k,atomic_mass
import matplotlib.pyplot as plt

KB=8.617333262e-5
CONV=160.21766208

def pressure(v,v0,b,bp):
    e=(v0/v)**(2/3)
    return 1.5*b*(e**3.5-e**2.5)*(1+.75*(bp-4)*(e-1))

def energy(v,u0,v0,b,bp):
    e=(v0/v)**(2/3)-1
    return u0+9*v0*b/16*(bp*e**3+e**2*(2-4*e))

def mjs(v,b,x,t):
    mass=(58.690*x+47.880*(1-x))*atomic_mass
    r=(3*v*1e-30/(4*np.pi))**(1/3)
    theta=hbar/k*.617*(6*np.pi**2)**(1/3)*(4*np.pi/3)**(1/6)*np.sqrt(b*1e9*r/mass)
    y=theta/t
    d=3/y**3*quad(lambda z:z**3/np.expm1(z) if z else 0,0,y)[0]
    return theta,4*d-3*np.log(-np.expm1(-y))

def occupations(p):
    from utils.write_input_from_default import generate_atom_type_array,reduce_concentration
    n=2*p['system_size']**3
    if p['vacancy_percentage']!=0 or p['defect_percentage']!=0: raise ValueError('Unsupported legacy defects')
    if 'atom_types' in p: a=np.asarray(p['atom_types'],dtype=int)
    else:
        state=np.random.get_state()
        try:
            np.random.seed(p['random_seed'])
            a,_,_=generate_atom_type_array(n)
            a,_,_=reduce_concentration(a,p['atom_type_to_reduce'],p['reduction_percentage'])
        finally: np.random.set_state(state)
    if a.shape!=(n,) or not np.isin(a,[1,2]).all(): raise ValueError('Invalid occupations')
    return a

def fit(root,manifest,pct,args,audit):
    from explore_multishell_entropy import measure
    names=[s.strip() for s in manifest.read_text().splitlines() if s.strip().startswith('simulation')]
    if len(names)!=13 or len(set(names))!=13: raise ValueError('Expected 13 unique simulations')
    points=[]; ref=None; grid=[]
    for name in names:
        folder=root/'simulations'/name
        p=json.loads((folder/'simulation_parameters.json').read_text())
        a=occupations(p); n=len(a); size=p['system_size']; t=p['temperature']; seed=p['random_seed']; x=np.count_nonzero(a==1)/n
        key=(size,t,seed,x)
        if ref is None: ref=a.copy(); refkey=key
        if key!=refkey or not np.array_equal(a,ref): raise ValueError('Inconsistent occupations or metadata across volumes')
        with np.load(folder/'thermo.npz',allow_pickle=False) as d:
            step=d['Step']; temp=d['Temp']; lat=p['lattice_parameter']; grid.append(lat)
            if len(np.unique(step))!=len(step) or step.max()!=p['ntimesteps']: raise ValueError('Incomplete thermo series')
            eligible=step>args.min_step
            mask=eligible & (np.abs(temp-t)<=args.tolerance)
            vals=[np.asarray(d[c])[mask] for c in ['Press','TotEng','Temp']]
            count=int(mask.sum())
            audit.append(dict(dataset=root.name,experiment=manifest.name,simulation=name,seed=seed,temperature_K=t,lattice_parameter_A=lat,n_eligible=int(eligible.sum()),n_selected=count,used=count>=args.min_samples,mean_selected_T_K=float(temp[mask].mean()) if count else np.nan))
            if count<args.min_samples: continue
            if not all(np.isfinite(z).all() for z in vals): raise ValueError('Nonfinite thermo data')
            pr,u,tm=[z.mean() for z in vals]
        points.append((lat,lat**3/2,pr*1e-4,u/n,tm,count))
    if not np.allclose(sorted(grid),np.linspace(2.94,3.06,13)): raise ValueError('Unexpected volume grid')
    if len(points)<args.min_volumes: raise ValueError(f'Only {len(points)} usable volumes')
    pts=np.array(sorted(points)); lat,v,pr,u,tm,counts=pts.T
    slope,intercept=np.polyfit(v,pr,1)
    vp=np.clip(-intercept/slope if slope<0 else v[np.argmin(abs(pr))],v.min(),v.max())
    pp,_=curve_fit(pressure,v,pr,p0=[vp,max(1,-vp*slope),4],bounds=([v.min()*.8,1e-8,0],[v.max()*1.2,np.inf,12]),maxfev=30000)
    ep,_=curve_fit(energy,v,u,p0=[u.min(),v[np.argmin(u)],max(.01,pp[1]/CONV),4],bounds=([-np.inf,v.min()*.8,1e-8,0],[np.inf,v.max()*1.2,np.inf,12]),maxfev=30000)
    v0,b,bp=pp; theta,sv=mjs(v0,b,x,t); ueq=energy(v0,*ep)
    occ=ref.reshape(size,size,size,2); nianti=np.count_nonzero(occ[...,1]==1); tianti=np.count_nonzero(occ[...,0]==2)
    if min(nianti,tianti)!=round(n*pct/100): raise ValueError('Unexpected complementary pair count')
    s=measure(occ)
    row=dict(dataset=root.name,experiment=manifest.name,pairs_pct=pct,x_Ni=x,temperature_K=t,seed=seed,n_atoms=n,a0_A=(2*v0)**(1/3),B_T_GPa=b,B_prime=bp,theta_K=theta,u_eV_atom=ueq,s_vib_kB=sv,pressure_rmse_GPa=np.sqrt(np.mean((pr-pressure(v,*pp))**2)),energy_rmse_eV_atom=np.sqrt(np.mean((u-energy(v,*ep))**2)),pressure_bracketed=bool(pr.min()<=0<=pr.max() and v.min()<=v0<=v.max()),energy_min_in_range=bool(v.min()<=ep[1]<=v.max()),B_energy_GPa=ep[2]*CONV,mean_T_K=tm.mean(),n_volumes=len(v),n_selected=int(counts.sum()),min_selected_per_volume=int(counts.min()),s_conf_srd_kB=s['s_conf_srd_kB'],s_conf_gsrd_kB=s['H_1'],s_conf_ideal_sublattice_kB=s['s_conf_ideal_sublattice_kB'])
    for tag,col in [('srd','s_conf_srd_kB'),('gsrd','s_conf_gsrd_kB'),('ideal','s_conf_ideal_sublattice_kB')]: row[f'f_{tag}_eV_atom']=ueq-KB*t*(sv+row[col])
    row['f_eV_atom']=row['f_gsrd_eV_atom']; return row

QUANTITIES={'a0_A':'Equilibrium lattice parameter (Å)','B_T_GPa':'Isothermal bulk modulus (GPa)','theta_K':'Debye temperature (K)','u_eV_atom':'Internal energy (eV/atom)','s_vib_kB':'Vibrational entropy (kB/atom)','f_eV_atom':'Free energy, gSRD (eV/atom)','s_conf_gsrd_kB':'Configurational entropy, gSRD (kB/atom)'}

def plots(df,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    df=df.copy(); keys=['temperature_K','x_Ni','seed']; df['x_Ni']=df.x_Ni.round(6)
    if df.duplicated(['pairs_pct']+keys).any(): raise ValueError('Duplicate condition')
    if not np.isfinite(df[list(QUANTITIES)].to_numpy()).all(): raise ValueError('Nonfinite fitted quantity')
    if not pd.api.types.is_bool_dtype(df.pressure_bracketed): raise ValueError('Expected Boolean pressure_bracketed')
    base=df[df.pairs_pct==0].set_index(keys)
    idx=pd.MultiIndex.from_frame(df[keys]); ref=base.reindex(idx)

    temps=sorted(df.temperature_K.unique()); pcts=sorted(df.pairs_pct.unique())
    for col,label in QUANTITIES.items():
        for delta in [False,True]:
            data=df.copy(); factor=1000 if delta and col.endswith('eV_atom') else 1
            data['flag']=~data.pressure_bracketed
            if delta:
                data[col]=(data[col]-ref[col].to_numpy())*factor
                data['flag'] |= ~ref.pressure_bracketed.fillna(False).to_numpy(dtype=bool)
            fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True); axes=axes.ravel()
            for ax,t in zip(axes,temps):
                for pct,g in data[data.temperature_K==t].groupby('pairs_pct'):
                    stats=g.groupby('x_Ni').agg(mean=(col,'mean'),std=(col,'std'),flag=('flag','any'),count=(col,'count')).reindex([.49,.495,.5,.505,.51,.515,.52]); stats['flag']=stats.flag.fillna(False).astype(bool)
                    line=ax.errorbar(stats.index*100,stats['mean'],yerr=stats['std'] if stats['std'].notna().any() else None,capsize=2,label=f'{pct:g}% pairs')
                    color=line.lines[0].get_color()
                    for flag in [False,True]:
                        s=stats[stats.flag==flag]; ax.plot(s.index*100,s['mean'],'o',color=color,markerfacecolor='none' if flag else color,markersize=5)
                if delta: ax.axhline(0,color='gray',ls='--',lw=.8)
                if col=='a0_A' and not delta: ax.axhline(3.06,color='gray',ls=':',lw=1)
                ax.set_title(f'{t:g} K'); ax.set_xlabel('Ni (at.%)'); ax.set_ylabel(('Δ ' if delta else '')+label.replace('eV/atom','meV/atom' if factor==1000 else 'eV/atom')); ax.legend(fontsize=8)
            for ax in axes[len(temps):]: ax.axis('off')
            fig.text(.5,.015,'Open marker: at least one unbracketed pressure fit in group'+(' or matched reference' if delta else '')+'; error bars: sample SD across available seeds (no bar for one seed).',ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.045,1,1)); fig.savefig(out/(col+('_delta' if delta else '')+'.png'),dpi=220); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.home()/'zenodo_validation/NiTi')
    ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'antisite_thermodynamics_filtered')
    ap.add_argument('--min-step',type=int,default=3500)
    ap.add_argument('--tolerance',type=float,default=20)
    ap.add_argument('--min-samples',type=int,default=1)
    ap.add_argument('--min-volumes',type=int,default=4)
    ap.add_argument('--seeds',type=int,nargs='+',default=[12345,12346,12347])
    args=ap.parse_args()
    if args.min_samples<1 or not 4<=args.min_volumes<=13 or args.tolerance<0: ap.error('Invalid thresholds')
    args.output.mkdir(parents=True,exist_ok=True); rows=[]; errors=[]; audit=[]
    for pct in [0,1,2]:
        root=args.root/f'antisite_{pct}pct'
        manifests=sorted((root/'experiments').glob('experiment[0-9]*'))
        if len(manifests)!=105: raise ValueError(f'{root}: expected 105 manifests')
        for m in manifests:
            try:
                names=[s.strip() for s in m.read_text().splitlines() if s.strip().startswith('simulation')]
                p=json.loads((root/'simulations'/names[0]/'simulation_parameters.json').read_text())
                if p['random_seed'] not in args.seeds: continue
                rows.append(fit(root,m,pct,args,audit))
            except Exception as exc:
                errors.append(dict(dataset=root.name,experiment=m.name,error=str(exc))); print('FAILED',m.name,exc)
    pd.DataFrame(audit).to_csv(args.output/'snapshot_selection.csv',index=False)
    pd.DataFrame(errors,columns=['dataset','experiment','error']).to_csv(args.output/'errors.csv',index=False)
    df=pd.DataFrame(rows); df.to_csv(args.output/'thermodynamics.csv',index=False)
    if df.empty: raise RuntimeError('No successful fits; inspect diagnostics')
    plots(df,args.output)
    print(f'Successful fits: {len(df)}; failed: {len(errors)}; output: {args.output}')

if __name__=='__main__': main()
