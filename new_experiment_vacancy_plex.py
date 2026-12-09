#!/usr/bin/env python3
"""B2 NiTi vacancy EOS plex; composition refers to the pre-vacancy crystal."""
import argparse
from itertools import product
from pathlib import Path
import subprocess
import numpy as np
from new_experiment_plex import make_atom_types
from utils.config import (simulations_path, executables_path, executable,
                          experiments_path, other_files, backend)
from utils.new_simulation_from_default import new_simulation_from_default
from utils.dir_structure_utils import find_next_available_file
from utils import default_dictionaries as defaults


def make_vacancy_configuration(system_size, ni_percent, seed,
                               vacancy_species='Ni', vacancy_percent=1.0):
    atoms, delta, species, reduction, _ = make_atom_types(
        system_size, ni_percent, seed, pair_fraction=0.0)
    n = len(atoms)
    if vacancy_species not in ('Ni', 'Ti'):
        raise ValueError('Vacancy species must be Ni or Ti')
    if not np.isfinite(vacancy_percent) or not 0 <= vacancy_percent <= 50:
        raise ValueError('Vacancy percentage must be between 0 and 50')
    atom_type = 1 if vacancy_species == 'Ni' else 2
    candidates = np.flatnonzero((np.arange(n) % 2 == atom_type-1)
                                & (atoms == atom_type))
    count = round(n * vacancy_percent / 100)
    if count > len(candidates):
        raise ValueError('Not enough correctly occupied sublattice sites')
    # Independent, reproducible stream for vacancy selection.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2026, atom_type]))
    indices = np.sort(rng.choice(candidates, size=count, replace=False))
    remaining = np.delete(atoms, indices)
    ni = int(np.count_nonzero(remaining == 1))
    ti = int(np.count_nonzero(remaining == 2))
    if ni != n//2+delta-(count if atom_type == 1 else 0) or ti != n//2-delta-(count if atom_type == 2 else 0):
        raise RuntimeError('Incorrect final species counts')
    return dict(atom_types=atoms, vacancy_indices=indices,
                atom_type_to_reduce=species, reduction_percentage=reduction,
                atom_type_to_remove=atom_type, defect_percentage=0.0,
                vacancy_percentage=vacancy_percent,
                vacancy_selection='explicit_correctly_occupied_sublattice',
                vacancy_rng='numpy.default_rng SeedSequence([random_seed,2026,atom_type_to_remove])',
                initial_ni_atomic_fraction=(n//2+delta)/n,
                final_ni_atomic_fraction=ni/(ni+ti), n_lattice_sites=n,
                n_atoms=ni+ti, n_ni_atoms=ni, n_ti_atoms=ti,
                n_ni_antisites=max(delta,0), n_ti_antisites=max(-delta,0),
                n_ni_vacancies=count if atom_type==1 else 0,
                n_ti_vacancies=count if atom_type==2 else 0,
                vacancy_site_fraction=count/n, vacancy_sublattice_fraction=2*count/n,
                complementary_antisite_pairs=0, complementary_antisite_pair_fraction=0.0,
                complementary_antisite_atom_fraction=0.0)


def verify_structure(path, params, a):
    """Check the actual written LAMMPS structure before submission."""
    lines = path.read_text().splitlines()
    header = next(int(s.split()[0]) for s in lines if s.endswith(' atoms'))
    start = lines.index('Atoms # atomic')+1
    rows = np.array([[float(v) for v in s.split()] for s in lines[start:] if s.strip()])
    expected = np.delete(params['atom_types'], params['vacancy_indices'])
    n = params['n_atoms']
    if header != n or rows.shape != (n,5) or not np.array_equal(rows[:,1], expected):
        raise RuntimeError(f'Wrong atom count or occupation: {path}')
    cells = np.indices((20,20,20)).reshape(3,-1).T
    coords = (cells[:,None,:]+np.array([[0,0,0],[.5,.5,.5]])).reshape(-1,3)*a
    coords = np.delete(coords, params['vacancy_indices'], axis=0)
    if not np.allclose(rows[:,2:], coords, rtol=0, atol=1e-7):
        raise RuntimeError(f'Wrong vacancy coordinates: {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('default_input_dictionary_name', choices=['lammps'])
    p.add_argument('--vacancy-species', choices=['Ni','Ti'], default='Ni')
    p.add_argument('--vacancy-percent', type=float, default=1.0, help='Percentage of all lattice sites')
    p.add_argument('--nproc', type=int, default=4)
    p.add_argument('--compositions', nargs='+', type=float, default=[49,49.5,50,50.5,51,51.5,52])
    p.add_argument('--temperatures', nargs='+', type=int, default=[200,300,400,500,600])
    p.add_argument('--seeds', nargs='+', type=int, default=[12345,12346,12347])
    p.add_argument('--lattice-parameters', nargs='+', type=float, default=[i/100 for i in range(294,307)])
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('-t','--test', action='store_true', help='Generate without submitting')
    args=p.parse_args()
    if not 1 <= args.nproc <= 40: p.error('nproc must be 1–40')
    for values, allowed in [(args.compositions,[49,49.5,50,50.5,51,51.5,52]),(args.temperatures,[200,300,400,500,600]),(args.seeds,[12345,12346,12347]),(args.lattice_parameters,[i/100 for i in range(294,307)])]:
        if len(set(values)) != len(values) or not set(values).issubset(allowed):
            p.error('Select distinct values from the original grid')
    configs={}
    for x, seed in product(args.compositions,args.seeds):
        try: configs[x,seed]=make_vacancy_configuration(20,x,seed,args.vacancy_species,args.vacancy_percent)
        except ValueError as e: p.error(str(e))
    grid=list(product(args.compositions,args.temperatures,args.seeds))
    lattice=args.lattice_parameters
    print(f'{len(grid)} experiments, {len(grid)*len(lattice)} simulations; backend={backend}; ranks={args.nproc}')
    for x in args.compositions:
        c=configs[x,args.seeds[0]]
        print(f'Initial Ni {x:g} at.% -> final Ni {100*c["final_ni_atomic_fraction"]:.6f} at.%; Ni={c["n_ni_atoms"]}, Ti={c["n_ti_atoms"]}; vacancies={c["n_ni_vacancies"]+c["n_ti_vacancies"]}')
    if args.plan: return
    default=getattr(defaults,args.default_input_dictionary_name)
    for x,temp,seed in grid:
        c=configs[x,seed]
        eid=find_next_available_file('experiment',experiments_path)
        manifest=Path(experiments_path)/eid
        description=['NiTi LAMMPS Birch-Murnaghan EOS experiment',
            'Structure: B2 NiTi with constitutional antisites and vacancies',
            f'Composition: Ni{x:g}Ti{100-x:g} (before vacancies)',
            f'Final Ni atomic percent: {100*c["final_ni_atomic_fraction"]:.8f}',
            f'Temperature: {temp} K','System size: 20 x 20 x 20',
            'Total lattice sites: 16000',f'Total atoms: {c["n_atoms"]}',
            f'Ni atoms: {c["n_ni_atoms"]}',f'Ti atoms: {c["n_ti_atoms"]}',
            f'Constitutional Ni antisites: {c["n_ni_antisites"]}',
            f'Constitutional Ti antisites: {c["n_ti_antisites"]}',
            'Complementary antisite pairs: 0',f'Ni vacancies: {c["n_ni_vacancies"]}',
            f'Ti vacancies: {c["n_ti_vacancies"]}',
            f'Vacancy site fraction: {100*c["vacancy_site_fraction"]:.6f}%',
            f'Vacancy sublattice fraction: {100*c["vacancy_sublattice_fraction"]:.6f}%',
            'Boundary conditions: Periodic',
            'Lattice parameters (Angstrom): '+', '.join(f'{a:.2f}' for a in lattice),
            f'Random seed: {seed}',f'MPI processes per simulation: {args.nproc}',
            f'Default input dictionary: {args.default_input_dictionary_name}',
            f'Number of simulations: {len(lattice)}','','']
        with manifest.open('x') as f: f.write('\n'.join(description))
        for a in lattice:
            params=dict(c, temperature=temp,lattice_parameter=a,system_size=20,random_seed=seed)
            sim=new_simulation_from_default(default,simulations_path,executables_path,executable,params,{'nproc':args.nproc},other_files=other_files,submit_job=False)
            with manifest.open('a') as f: f.write(sim+'\n')
            path=Path(simulations_path)/sim
            verify_structure(path/'atoms_positions.data',params,a)
            if not args.test:
                cmd=['sbatch','./runc.sbatch'] if backend=='jakar' else ['bash','./runc.sh']
                subprocess.run(cmd,cwd=path,check=True)
        print(f'Completed generation: {eid}')

if __name__=='__main__': main()
