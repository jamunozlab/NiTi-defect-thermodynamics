#!/usr/bin/env python
"""Generate independent EOS experiments with exact complementary antisite counts."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
from utils.config import (simulations_path, executables_path, executable,
                          experiments_path, other_files, backend)
from utils.new_simulation_from_default import new_simulation_from_default
from utils.dir_structure_utils import find_next_available_file
from utils.write_input_from_default import generate_atom_type_array, reduce_concentration
import utils.default_dictionaries as defaults


def make_atom_types(system_size, ni_percent, seed, pair_fraction=0.01):
    n = 2 * system_size**3
    delta = round(n * (ni_percent - 50) / 100)
    species = 2 if delta >= 0 else 1
    reduction = (abs(delta) + 0.5) / n if delta else 0.0
    # Reproduce the constitutional disorder of the original generator.
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        atoms, _, _ = generate_atom_type_array(n)
        atoms, _, _ = reduce_concentration(atoms, species, reduction)
        # Select only correctly occupied sites; never undo constitutional defects.
        ni_sites = np.flatnonzero((np.arange(n) % 2 == 0) & (atoms == 1))
        ti_sites = np.flatnonzero((np.arange(n) % 2 == 1) & (atoms == 2))
        pairs = round(pair_fraction * n)
        atoms[np.random.choice(ni_sites, pairs, replace=False)] = 2
        atoms[np.random.choice(ti_sites, pairs, replace=False)] = 1
    finally:
        np.random.set_state(state)
    assert np.count_nonzero(atoms == 1) == n//2 + delta
    assert np.count_nonzero(atoms[1::2] == 1) == max(delta, 0) + pairs
    assert np.count_nonzero(atoms[::2] == 2) == max(-delta, 0) + pairs
    return atoms, delta, species, reduction, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('default_input_dictionary_name', choices=['lammps'])
    parser.add_argument('-t', '--test', action='store_true', help='Generate without executing')
    parser.add_argument('--nproc', type=int, default=4)
    parser.add_argument('--compositions', nargs='+', type=float, default=[49,49.5,50,50.5,51,51.5,52])
    parser.add_argument('--temperatures', nargs='+', type=int, default=[200,300,400,500,600])
    parser.add_argument('--seeds', nargs='+', type=int, default=[12345,12346,12347])
    parser.add_argument('--plan', action='store_true', help='Print counts without writing anything')
    parser.add_argument(
        '--antisite-pairs',
        type=float,
        default=1.0,
        help='Additional antisite pairs as percentage of total lattice sites'
    )
    args = parser.parse_args()
    if not 0 <= args.antisite_pairs <= 48:
        parser.error('Antisite pair percentage must be between 0 and 48')
    pair_fraction = args.antisite_pairs / 100
    if not 1 <= args.nproc <= 40:
        parser.error('nproc must be 1–40')
    for values, allowed in [(args.compositions,[49,49.5,50,50.5,51,51.5,52]),(args.temperatures,[200,300,400,500,600]),(args.seeds,[12345,12346,12347])]:
        if len(set(values)) != len(values) or not set(values).issubset(allowed):
            parser.error('Select distinct values from the original experimental grid')
    grid = list(product(args.compositions,args.temperatures,args.seeds))
    lattice = [i/100 for i in range(294,307)]
    print(f'{len(grid)} experiments, {len(grid)*len(lattice)} simulations; backend={backend}; ranks={args.nproc}')
    print(f'Additional antisite pairs: {args.antisite_pairs:g}%')
    print(f'Additional antisite atoms: {2*args.antisite_pairs:g}%')
    if args.plan:
        return
    default = getattr(defaults,args.default_input_dictionary_name)
    for x, temp, seed in grid:
        atoms, delta, species, reduction, pairs = make_atom_types(20,x,seed,pair_fraction)
        n = len(atoms)
        experiment_id = find_next_available_file('experiment', experiments_path)
        manifest = Path(experiments_path)/experiment_id
        description = [
            'NiTi LAMMPS Birch-Murnaghan EOS experiment',
            'Purpose: Energy-volume and pressure-volume analysis',
            'Structure: B2 NiTi with constitutional and complementary antisites',
            f'Composition: Ni{x:g}Ti{100-x:g}', f'Temperature: {temp} K',
            'System size: 20 x 20 x 20', f'Total atoms: {n}',
            f'Ni atoms: {n//2+delta}', f'Ti atoms: {n//2-delta}',
            'Boundary conditions: Periodic',
            'Lattice parameters (Angstrom): '+', '.join(f'{a:.2f}' for a in lattice),
            'Lattice parameter increment: 0.01 Angstrom',
            f'Constitutional Ni antisites: {max(delta,0)}',
            f'Constitutional Ti antisites: {max(-delta,0)}',
            f'Constitutional antisite fraction: {100*abs(delta)/n:.2f}%',
            f'Complementary antisite pairs: {pairs}',
            f'Complementary antisite atoms: {2*pairs}',
            f'Complementary antisite pair fraction: {100*pairs/n:.2f}%',
            f'Complementary antisite atom fraction: {200*pairs/n:.2f}%',
            f'Total Ni antisites: {max(delta,0)+pairs}',
            f'Total Ti antisites: {max(-delta,0)+pairs}',
            'No vacancies', f'Random seed: {seed}',
            f'MPI processes per simulation: {args.nproc}',
            f'Default input dictionary: {args.default_input_dictionary_name}',
            f'Number of simulations: {len(lattice)}', '', '' ]
        # Record each generated simulation immediately, including in a partial experiment.
        with manifest.open('x') as f:
            f.write('\n'.join(description))
        for a in lattice:
            params = dict(temperature=temp, lattice_parameter=a, system_size=20,
                          atom_type_to_reduce=species, reduction_percentage=reduction,
                          defect_percentage=0.0, vacancy_percentage=0.0,
                          atom_type_to_remove=1, random_seed=seed,
                          atom_types=atoms, complementary_antisite_pairs=pairs,
                          complementary_antisite_pair_fraction=pairs/n,
                          complementary_antisite_atom_fraction=2*pairs/n)
            sim = new_simulation_from_default(default, simulations_path, executables_path,
                    executable, params, {'nproc':args.nproc}, other_files=other_files,
                    submit_job=False)
            with manifest.open('a') as f:
                f.write(sim+'\n')
            if not args.test:
                import subprocess
                cmd = ['sbatch','./runc.sbatch'] if backend == 'jakar' else ['bash','./runc.sh']
                subprocess.run(cmd,cwd=Path(simulations_path)/sim,check=True)
        print(f'Completed generation: {experiment_id}')


if __name__ == '__main__':
    main()
