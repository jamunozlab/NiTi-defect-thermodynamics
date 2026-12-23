#!/usr/bin/env python
"""Extract default or custom thermodynamics and archive completed LAMMPS output."""
import gzip
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
import numpy as np

COLUMNS = ('Step', 'Temp', 'E_pair', 'E_mol', 'TotEng', 'Press')
REQUIRED_COLUMNS = ('Step', 'Temp', 'TotEng', 'Press')


def open_log(path):
    path = Path(path)
    if path.is_file():
        return gzip.open(path, 'rt') if path.suffix == '.gz' else path.open('r')
    return gzip.open(str(path) + '.gz', 'rt')


def read_thermo_data(simulation_path, output_filename='log.lammps'):
    """Read the last production thermo table, preserving recorded columns."""
    tables = []
    rows = columns = None
    in_run = False
    with open_log(Path(simulation_path) / output_filename) as log:
        for line in log:
            parts = line.split()
            if parts and parts[0] == 'run' and len(parts) >= 2:
                in_run = True
                rows = columns = None
                continue
            if line.strip().startswith('Loop time of'):
                rows = columns = None
                in_run = False
                continue
            if not in_run:
                continue
            if parts and parts[0] == 'Step':
                rows = columns = None
                if (all(name in parts for name in REQUIRED_COLUMNS)
                    and ('PotEng' in parts or all(name in parts for name in ('E_pair', 'E_mol')))):
                    columns = tuple(parts)
                    rows = []
                    tables.append((columns, rows))
                continue
            if rows is None:
                continue
            try:
                if len(parts) != len(columns):
                    raise ValueError
                rows.append([float(value) for value in parts])
            except (ValueError, IndexError):
                rows = columns = None
    if not tables or not tables[-1][1]:
        raise ValueError('No production run thermo table found')
    columns, rows = tables[-1]
    table = np.asarray(rows, dtype=float)
    if not np.isfinite(table).all():
        raise ValueError('Nonfinite production thermo data')
    data = {name: table[:, i] for i, name in enumerate(columns)}
    for name in ('Step', 'Atoms'):
        if name in data:
            if not np.all(data[name] == np.rint(data[name])):
                raise ValueError(f'Noninteger {name} values')
            data[name] = data[name].astype(np.int64)
    if np.any(np.diff(data['Step']) <= 0):
        raise ValueError('Nonmonotonic production timesteps')
    if 'PotEng' not in data:
        data['PotEng'] = data['E_pair'] + data['E_mol']
    if 'KinEng' not in data:
        data['KinEng'] = data['TotEng'] - data['PotEng']
    return data


def read_thermo(simulation_path, output_filename='log.lammps'):
    """Legacy six-column interface; unavailable components are NaN."""
    data = read_thermo_data(simulation_path, output_filename)
    missing = np.full(len(data['Step']), np.nan)
    return np.column_stack([data.get(name, missing) for name in COLUMNS])


def get_thermo_scalars_from_lammps_log_file(scalar, simulation_path, output_filename='log.lammps'):
    data = read_thermo_data(simulation_path, output_filename)
    if scalar not in data:
        raise ValueError(f'Scalar unavailable: {scalar}. Available scalars: {", ".join(data)}')
    return data[scalar]


def etl(simulation_path, input_filename='inputc', output_filename='log.lammps', verbose=False):
    data = read_thermo_data(simulation_path, output_filename)
    output = Path(simulation_path) / 'thermo.npz'
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.npz', delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        np.savez_compressed(temp, **data)
        with np.load(temp, allow_pickle=False) as check:
            for key, value in data.items():
                if not np.array_equal(check[key], value, equal_nan=True):
                    raise ValueError(f'NPZ verification failed: {key}')
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    if verbose:
        print(f"Saved {len(data['Step'])} thermo records to {output}")
        print(f"Columns: {', '.join(data)}")
    return output


def require_completed(path, output_filename='log.lammps'):
    path = Path(path)
    with open_log(path / output_filename) as stream:
        lines = [line.strip() for line in stream if line.strip()]
    if not lines or not lines[-1].startswith('Total wall time:') or 'All done' not in lines:
        raise ValueError('Simulation has no final completion marker')
    with (path / 'simulation_parameters.json').open() as stream:
        expected = int(json.load(stream)['ntimesteps'])
    data = read_thermo_data(path, output_filename)
    if data['Step'][-1] != expected or not all(np.isfinite(values).all() for values in data.values()):
        raise ValueError('Incomplete or nonfinite production thermo data')


def same_bytes(a, b):
    while True:
        x, y = a.read(1024 * 1024), b.read(1024 * 1024)
        if x != y:
            return False
        if not x:
            return True


def archive_raw(simulation_path, output_filename='log.lammps', verbose=False):
    path = Path(simulation_path)
    require_completed(path, output_filename)
    if not (path / 'thermo.npz').is_file():
        raise ValueError('Missing thermo.npz')
    snapshots = sorted(p for p in path.glob('dump.NiTi.*') if p.is_file() and not p.is_symlink())
    archive = path / 'trajectory.tar.gz'
    if snapshots:
        if not archive.exists():
            with tempfile.NamedTemporaryFile(dir=path, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                with tarfile.open(temp, 'w:gz', compresslevel=3) as tar:
                    for p in snapshots:
                        tar.add(p, arcname=p.name, recursive=False)
                verify_tar(temp, snapshots)
                os.replace(temp, archive)
            finally:
                temp.unlink(missing_ok=True)
        verify_tar(archive, snapshots)
        for p in snapshots:
            p.unlink()
    for name in dict.fromkeys([output_filename, 'output.txt', 'minimized_structure.data']):
        p = path / name
        if not p.is_file() or p.is_symlink() or p.suffix == '.gz':
            continue
        dest = p.with_name(p.name + '.gz')
        if not dest.exists():
            with tempfile.NamedTemporaryFile(dir=path, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                with p.open('rb') as src, gzip.open(temp, 'wb', compresslevel=3) as out:
                    shutil.copyfileobj(src, out)
                with p.open('rb') as src, gzip.open(temp, 'rb') as out:
                    if not same_bytes(src, out):
                        raise ValueError(f'Gzip verification failed: {p}')
                os.replace(temp, dest)
            finally:
                temp.unlink(missing_ok=True)
        with p.open('rb') as src, gzip.open(dest, 'rb') as out:
            if not same_bytes(src, out):
                raise ValueError(f'Existing gzip differs: {dest}')
        p.unlink()
    if verbose:
        print(f'Archived raw output in {path}')


def verify_tar(archive, snapshots):
    with tarfile.open(archive, 'r:gz') as tar:
        expected = {p.name: p for p in snapshots}
        seen = set()
        for member in tar:
            if member.name in expected:
                if not member.isfile() or member.name in seen:
                    raise ValueError(f'Invalid archive member: {member.name}')
                with expected[member.name].open('rb') as src, tar.extractfile(member) as out:
                    if not same_bytes(src, out):
                        raise ValueError(f'Archive differs: {member.name}')
                seen.add(member.name)
        if seen != set(expected):
            raise ValueError('Archive missing snapshots')
