"""Regenerate composition figures from existing CSV, including extrapolated fits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

QUANTITIES={'a0_A':'Equilibrium lattice parameter (Å)','B_T_GPa':'Isothermal bulk modulus (GPa)','theta_K':'Debye temperature (K)','u_eV_atom':'Internal energy (eV/atom)','s_vib_kB':'Vibrational entropy (kB/atom)','f_eV_atom':'Free energy, gSRD (eV/atom)','s_conf_gsrd_kB':'Configurational entropy, gSRD (kB/atom)'}

def plots(df,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    df=df.copy(); keys=['temperature_K','x_Ni','seed']; df['x_Ni']=df.x_Ni.round(6)
    if df.duplicated(['pairs_pct']+keys).any(): raise ValueError('Duplicate condition')
    if not df.groupby(['pairs_pct','temperature_K','x_Ni']).size().eq(2).all(): raise ValueError('Expected two seeds per condition')
    if not np.isfinite(df[list(QUANTITIES)].to_numpy()).all(): raise ValueError('Nonfinite fitted quantity')
    if not pd.api.types.is_bool_dtype(df.pressure_bracketed): raise ValueError('Expected Boolean pressure_bracketed')
    base=df[df.pairs_pct==0].set_index(keys)
    idx=pd.MultiIndex.from_frame(df[keys]); ref=base.reindex(idx)
    if ref.pressure_bracketed.isna().any(): raise ValueError('Missing matched reference')
    temps=sorted(df.temperature_K.unique()); pcts=sorted(df.pairs_pct.unique())
    for col,label in QUANTITIES.items():
        for delta in [False,True]:
            data=df.copy(); factor=1000 if delta and col.endswith('eV_atom') else 1
            data['flag']=~data.pressure_bracketed
            if delta:
                data[col]=(data[col]-ref[col].to_numpy())*factor
                data['flag'] |= ~ref.pressure_bracketed.to_numpy()
            fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True); axes=axes.ravel()
            for ax,t in zip(axes,temps):
                for pct,g in data[data.temperature_K==t].groupby('pairs_pct'):
                    stats=g.groupby('x_Ni').agg(mean=(col,'mean'),std=(col,'std'),flag=('flag','any'))
                    line=ax.errorbar(stats.index*100,stats['mean'],yerr=stats['std'],capsize=2,label=f'{pct:g}% pairs')
                    color=line.lines[0].get_color()
                    for flag in [False,True]:
                        s=stats[stats.flag==flag]; ax.plot(s.index*100,s['mean'],'o',color=color,markerfacecolor='none' if flag else color,markersize=5)
                if delta: ax.axhline(0,color='gray',ls='--',lw=.8)
                if col=='a0_A' and not delta: ax.axhline(3.06,color='gray',ls=':',lw=1)
                ax.set_title(f'{t:g} K'); ax.set_xlabel('Ni (at.%)'); ax.set_ylabel(('Δ ' if delta else '')+label.replace('eV/atom','meV/atom' if factor==1000 else 'eV/atom')); ax.legend(fontsize=8)
            for ax in axes[len(temps):]: ax.axis('off')
            fig.text(.5,.015,'Open marker: at least one unbracketed pressure fit in group'+(' or matched reference' if delta else '')+'; error bars: standard deviation of seeds 12345 and 12346.',ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.045,1,1)); fig.savefig(out/(col+('_delta' if delta else '')+'.png'),dpi=220); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__); root=Path(__file__).resolve().parent
    p.add_argument('--csv',type=Path,default=root/'antisite_thermodynamics/thermodynamics.csv'); p.add_argument('--output',type=Path,default=root/'antisite_thermodynamics_two_seeds'); a=p.parse_args()
    df=pd.read_csv(a.csv); df=df[df.seed.isin([12345,12346])].copy();
    if len(df)!=210: raise ValueError("Expected 210 retained fits")
    a.output.mkdir(parents=True,exist_ok=True); df.to_csv(a.output/"thermodynamics.csv",index=False); plots(df,a.output); print(f'Plotted {len(df)} fits, including {(~df.pressure_bracketed).sum()} unbracketed fits; output: {a.output}')
if __name__=='__main__': main()
