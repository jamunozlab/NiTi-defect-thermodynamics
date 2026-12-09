#!/usr/bin/env python3
"""Offload completed, archived simulation files; dry run unless --execute."""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile

FILES = ('trajectory.tar.gz', 'minimized_structure.data.gz')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiments', nargs='+')
    p.add_argument('--destination', required=True, type=Path)
    p.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parent)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--plan', action='store_true')
    g.add_argument('--execute', action='store_true')
    a = p.parse_args()
    root = a.repo_root.resolve()
    dest = a.destination.resolve()
    if dest == root or root in dest.parents or dest in root.parents:
        p.error('Destination must be separate from repository')
    names = set()
    for exp in a.experiments:
        if not re.fullmatch(r'experiment\d{6}', exp):
            p.error(f'Invalid experiment: {exp}')
        entries = [s.strip() for s in (root/'experiments'/exp).read_text().splitlines() if s.strip().startswith('simulation')]
        if not entries or any(not re.fullmatch(r'simulation\d{6}', s) for s in entries):
            p.error(f'Invalid or empty manifest: {exp}')
        names.update(entries)
    tasks = []
    already = 0
    for name in sorted(names):
        d = root/'simulations'/name
        if not (d/'thermo.npz').is_file() or any(d.glob('dump.NiTi.*')):
            raise RuntimeError(f'Incomplete ETL: {d}')
        with gzip.open(d/'output.txt.gz', 'rt') as f:
            lines = [s.strip() for s in f if s.strip()]
        if 'All done' not in lines or not lines[-1].startswith('Total wall time:'):
            raise RuntimeError(f'Incomplete run: {d}')
        for filename in FILES:
            src = d/filename
            dst = dest/'simulations'/name/filename
            if src.is_symlink():
                if src.resolve() != dst or not dst.is_file():
                    raise RuntimeError(f'Unexpected or broken link: {src}')
                already += 1
                continue
            if not src.is_file() or dst.is_symlink() or (dst.exists() and not dst.is_file()):
                raise RuntimeError(f'Invalid source or destination: {src}, {dst}')
            tasks.append((src,dst,src.stat().st_size))
    total = sum(n for _,_,n in tasks)
    ancestor = dest
    while not ancestor.exists():
        ancestor = ancestor.parent
    needed = sum(n for _,dst,n in tasks if not dst.exists())
    print(f'{len(names)} simulations; {len(tasks)} files to offload; {already} already linked')
    print(f'Logical bytes to offload: {total:,} ({total/2**30:.2f} GiB)')
    print(f'Destination: {dest}')
    print(f'Available filesystem space: {shutil.disk_usage(ancestor).free/2**30:.2f} GiB')
    if not a.execute:
        print('PLAN ONLY: no files changed')
        return
    if shutil.disk_usage(ancestor).free < needed:
        raise RuntimeError('Insufficient destination filesystem space')
    for i,(src,dst,n) in enumerate(tasks,1):
        dst.parent.mkdir(parents=True,exist_ok=True)
        expected = digest(src)
        if not dst.exists():
            fd,tmpname = tempfile.mkstemp(prefix='.offload-',dir=dst.parent)
            os.close(fd)
            tmp = Path(tmpname)
            try:
                shutil.copy2(src,tmp)
                if tmp.stat().st_size != n or digest(tmp) != expected:
                    raise RuntimeError(f'Copy verification failed: {src}')
                with tmp.open('rb') as f:
                    os.fsync(f.fileno())
                os.link(tmp,dst)  # never overwrite an existing destination
            finally:
                tmp.unlink(missing_ok=True)
        if dst.stat().st_size != n or digest(dst) != expected or digest(src) != expected:
            raise RuntimeError(f'Checksum mismatch: {src}')
        # Atomically replace the original with a link only after verification.
        with tempfile.TemporaryDirectory(prefix='.offload-',dir=src.parent) as td:
            link = Path(td)/'link'
            link.symlink_to(dst)
            os.replace(link,src)
        print(f'[{i}/{len(tasks)}] {src.parent.name}/{src.name} SHA256={expected}',flush=True)
    print('Offload complete.')

if __name__ == '__main__':
    main()
