#!/usr/bin/env python3
"""Archive experiment manifests and their simulation directories using GNU tar.
Run without --execute for a plan. --remove-originals requires --execute and
--confirm-published. Stop all writers to the selected simulations first.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

EXP = re.compile(r'experiment\d{6}')
SIM = re.compile(r'simulation\d{6}')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def run(*args, root, stdout=None):
    subprocess.run(args, cwd=root, stdout=stdout, check=True)


def collect(root, names):
    sims = set()
    manifests = []
    for name in sorted(set(names)):
        if not EXP.fullmatch(name):
            raise ValueError(f'Invalid experiment name: {name}')
        rel = Path('experiments') / name
        p = root / rel
        if p.is_symlink() or not p.is_file():
            raise ValueError(f'Not a regular manifest: {p}')
        found = set()
        for line in p.read_text().splitlines():
            # Manifest simulation entries start with the simulation identifier.
            m = re.match(r'^\s*(simulation\d{6})(?!\w)', line)
            if m:
                found.add(m.group(1))
        if not found:
            raise ValueError(f'No simulation entries in {p}')
        sims.update(found)
        manifests.append(str(rel))
    return manifests, sorted('simulations/' + s for s in sims)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiments', nargs='+')
    p.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--destination', type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--execute', action='store_true')
    p.add_argument('--remove-originals', action='store_true')
    p.add_argument('--confirm-published', action='store_true', help='Assert that the dataset is published; not an online check')
    a = p.parse_args()
    if a.remove_originals and not (a.execute and a.confirm_published):
        p.error('--remove-originals requires --execute and --confirm-published')
    root = a.repo_root.resolve(strict=True)
    dest = a.destination.resolve()
    for folder in ('simulations', 'experiments'):
        if (root / folder).is_symlink() or not (root / folder).is_dir():
            raise ValueError(f'Expected real directory: {root / folder}')
        if dest == root / folder or root / folder in dest.parents:
            raise ValueError('Destination must be outside simulation and experiment trees')
    manifests, sims = collect(root, a.experiments)
    paths = manifests + sims
    # Refuse removal if another manifest refers to any selected simulation.
    if a.remove_originals:
        selected = set(manifests)
        for f in (root / 'experiments').iterdir():
            if EXP.fullmatch(f.name) and str(f.relative_to(root)) not in selected:
                if f.is_symlink() or not f.is_file():
                    raise ValueError(f'Cannot check references in {f}')
                other = set(re.findall(r'(?m)^\s*(simulation\d{6})(?!\w)', f.read_text()))
                overlap = other & {Path(s).name for s in sims}
                if overlap:
                    raise ValueError(f'Shared simulations in {f}: {sorted(overlap)}')
    for rel in sims:
        d = root / rel
        if d.is_symlink() or not d.is_dir():
            raise ValueError(f'Missing or non-directory simulation: {d}')
    print(f'{len(manifests)} experiments; {len(sims)} unique simulations', flush=True)
    print(f'Destination: {dest}\nRemove originals: {a.remove_originals}', flush=True)
    if not a.execute:
        print('Plan only; no changes made.')
        return
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / 'complete_plex.tar'
    checksum = dest / 'SHA256SUMS.txt'
    inventory = dest / 'contents.txt'
    lock = dest / '.archive.lock'
    # Exclusive lock prevents simultaneous operations on this destination.
    lock.mkdir()
    try:
        for f in (archive, checksum, inventory):
            if f.is_symlink():
                raise ValueError(f'Refusing symbolic link: {f}')
        with tempfile.TemporaryDirectory(prefix='.archive-', dir=dest) as tmp:
            tmp = Path(tmp)
            candidate = archive if archive.exists() else tmp / archive.name
            if not archive.exists():
                listing = tmp / 'paths'
                listing.write_bytes(b''.join(os.fsencode(x) + b'\0' for x in paths))
                run('tar', '-cf', str(candidate), '--null', '-T', str(listing), root=root)
            # Check exact top-level selection, duplicates and unsafe member paths.
            expected = set(paths)
            seen = set()
            tops = set()
            with tarfile.open(candidate, 'r:') as tf:
                for member in tf:
                    name = member.name.rstrip('/')
                    parts = name.split('/')
                    if len(parts) < 2 or any(x in ('', '.', '..') for x in parts):
                        raise ValueError(f'Unexpected archive path: {name}')
                    top = '/'.join(parts[:2])
                    if top not in expected or name in seen:
                        raise ValueError(f'Unexpected or duplicate archive member: {name}')
                    seen.add(name)
                    if name == top:
                        tops.add(top)
            if tops != expected:
                raise ValueError('Archive does not contain exactly the requested roots')
            run('tar', '-df', str(candidate), root=root)
            # tar --compare does not detect extra files added to source directories.
            current = set(manifests)
            for rel in sims:
                current.add(rel)
                for directory, dirs, files in os.walk(root / rel, followlinks=False):
                    current.update(str((Path(directory) / n).relative_to(root)) for n in dirs + files)
            if current != seen:
                raise ValueError('Source and archive inventories differ')
            sha = digest(candidate)
            if checksum.exists():
                if checksum.read_text().split() != [sha, archive.name]:
                    raise ValueError('Existing checksum does not match archive')
            with (tmp / 'contents.txt').open('w') as f:
                run('tar', '-tf', str(candidate), root=root, stdout=f)
            (tmp / 'SHA256SUMS.txt').write_text(f'{sha}  {archive.name}\n')
            if candidate != archive:
                os.replace(candidate, archive)
            os.replace(tmp / 'contents.txt', inventory)
            os.replace(tmp / 'SHA256SUMS.txt', checksum)
            if digest(archive) != sha:
                raise ValueError('Final archive checksum verification failed')
            print('Archive comparison and SHA256 verification PASSED', flush=True)
            if a.remove_originals:
                # All writers must remain stopped through deletion.
                for rel in sims:
                    shutil.rmtree(root / rel)
                print(f'Removed {len(sims)} simulation directories; retained manifests.')
            else:
                print('Original simulation directories retained.')
    finally:
        lock.rmdir()


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
