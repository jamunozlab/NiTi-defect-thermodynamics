#!/usr/bin/env python3
import argparse
import tarfile
from pathlib import Path
from utils.lammps_etl_utils import etl, archive_raw, require_completed


def read_experiment_file(experiment_path):
    with open(experiment_path) as f:
        return [line.strip() for line in f if line.strip().startswith('simulation')]


def etl_experiment(experiment_name, repo_root=None, input_filename='inputc',
                   output_filename='log.lammps', verbose=False, gzip_raw=False):
    repo_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent
    names = read_experiment_file(repo_root / 'experiments' / experiment_name)
    outputs = []
    archived = 0
    for name in names:
        path = repo_root / 'simulations' / name
        try:
            if gzip_raw:
                require_completed(path, output_filename)
            output = etl(str(path), input_filename, output_filename, verbose)
            outputs.append(output)
            if gzip_raw:
                archive_raw(path, output_filename, verbose)
                archived += 1
        except (OSError, ValueError, KeyError, tarfile.TarError, EOFError) as err:
            print(f'WARNING: {name}: {err}')
    print(f'{experiment_name}: wrote {len(outputs)} NPZ files; archived {archived} simulations.')
    return outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract LAMMPS thermodynamics and optionally archive raw output.')
    parser.add_argument('experiment_name', nargs='+')
    parser.add_argument('--repo_root', default=None)
    parser.add_argument('--input_filename', default='inputc')
    parser.add_argument('--output_filename', default='log.lammps')
    parser.add_argument('-v', '--verbose', action='store_true')
    parser.add_argument('--gzip', action='store_true', help='Archive raw output only after completed-run ETL and verification.')
    args = parser.parse_args()
    for name in args.experiment_name:
        etl_experiment(name, args.repo_root, args.input_filename, args.output_filename, args.verbose, args.gzip)
