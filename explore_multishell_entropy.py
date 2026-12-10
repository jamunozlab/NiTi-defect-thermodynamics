"""Exploratory B2 shell entropies; run from repository root."""
import json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from models.configurational_entropy import analyze, entropy_srd
from utils.write_input_from_default import generate_atom_type_array, reduce_concentration


def shell_counts(occ):
    out=[]
    for r2,z in [(3,8),(4,6),(8,12),(11,24)]:
        offsets=[np.array(d) for d in product(range(-3,4),repeat=3)
                 if sum(v*v for v in d)==r2 and len({v%2 for v in d})==1]
        assert len(offsets)==z
        k=np.zeros_like(occ,dtype=int)
        for b in (0,1):
            for d in offsets:
                target=(b+d[0])%2
                shift=(b+d-target)//2
                k[...,b]+=np.roll(occ[...,target]==1,tuple(-shift),axis=(0,1,2))
        out.append(k)
    return out


def conditional(x, features):
    _,g=np.unique(np.column_stack(features),axis=0,return_inverse=True)
    counts=np.bincount(2*g+x,minlength=2*(g.max()+1)).reshape(-1,2)
    i,j=np.nonzero(counts)
    return float(-np.sum(counts[i,j]*np.log(counts[i,j]/counts.sum(axis=1)[i]))/len(x))


def measure(occ):
    result=analyze(occ)
    x=(occ.ravel()==1).astype(int)
    L=np.tile([0,1],len(x)//2)
    features=[]
    for m,(k,z) in enumerate(zip(shell_counts(occ),(8,6,12,24)),1):
        k=k.ravel(); features.append(k)
        p=np.array([[k[x==1].sum(),(z-k[x==1]).sum()],
                    [k[x==0].sum(),(z-k[x==0]).sum()]])/(z*len(x))
        result[f'SRD_{m}']=entropy_srd(p)
        result[f'H_{m}']=conditional(x,features)
        result[f'H_L_{m}']=conditional(x,[L]+features)
    assert np.isclose(result['SRD_1'],result['s_conf_srd_kB'])
    return result


def main():
    root=Path.home()/'zenodo_validation/NiTi'
    rows=[]
    for dataset in sorted(root.glob('antisite_*pct')):
        for path in sorted(dataset.glob('simulations/*/simulation_parameters.json')):
            p=json.loads(path.read_text())
            if p['temperature']!=400 or not np.isclose(p['lattice_parameter'],3): continue
            size=p['system_size']; n=2*size**3
            if 'atom_types' in p: atoms=np.asarray(p['atom_types'],dtype=int)
            else:
                assert p['defect_percentage']==p['vacancy_percentage']==0
                state=np.random.get_state()
                try:
                    np.random.seed(p['random_seed'])
                    atoms,_,_=generate_atom_type_array(n)
                    atoms,_,_=reduce_concentration(atoms,p['atom_type_to_reduce'],p['reduction_percentage'])
                finally: np.random.set_state(state)
            occ=atoms.reshape(size,size,size,2)
            rows.append(dict(dataset=dataset.name,seed=p['random_seed'],simulation=path.parent.name,**measure(occ)))
    df=pd.DataFrame(rows)
    if len(df)!=63: print(f'WARNING: expected 63 configurations, found {len(df)}')
    output_path = Path(__file__).resolve().parent / "multishell_entropy.csv"
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")
    cols=['s_conf_ideal_sublattice_kB']+[f'{prefix}_{m}' for prefix in ('SRD','H','H_L') for m in range(1,5)]
    df["x_Ni"] = df["x_Ni"].round(6)
    assert len(df) == 63
    counts = df.groupby(["dataset", "x_Ni"]).size()
    assert len(counts) == 21
    assert (counts == 3).all()
    df.to_csv(output_path, index=False)
    print(df.groupby(['dataset','x_Ni'])[cols].mean().round(6).to_string())
    print('Saved multishell_entropy.csv')

if __name__=='__main__': main()
