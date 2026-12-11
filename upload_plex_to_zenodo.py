#!/usr/bin/env python3
"""Package completed NiTi experiments and upload to an existing Zenodo draft."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import urllib.request
import urllib.parse
from collections import defaultdict


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiments', nargs='+')
    p.add_argument('--repo-root', type=Path, default=Path.cwd())
    p.add_argument('--staging-dir', type=Path)
    p.add_argument('--deposit-id', type=int)
    p.add_argument('--dataset', choices=['plex', 'formation'], default='plex')
    p.add_argument('--package-only', action='store_true', help='Build local archives without contacting Zenodo')
    p.add_argument('--plan', action='store_true')
    p.add_argument('--upload', action='store_true')
    args = p.parse_args()
    root = args.repo_root.resolve()
    groups = defaultdict(list)
    seen = set()
    small = []
    if len(set(args.experiments)) != len(args.experiments): p.error('Duplicate experiments')
    if args.dataset == 'formation' and set(args.experiments) != {f'experiment{i:06d}' for i in range(20,65)}:
        p.error('Formation dataset requires exactly experiments 000020–000064')
    for name in args.experiments:
        if not re.fullmatch(r'experiment\d{6}', name): p.error('Invalid experiment name')
        manifest = root/'experiments'/name
        content = manifest.read_text()
        sims = [line.strip() for line in content.splitlines() if re.fullmatch(r'simulation\d{6}', line.strip())]
        if args.dataset == 'formation':
            number = int(name[-6:])
            mapping = [
                ('Ni50Ti50_vacancies', range(20,26)),
                ('Ni51Ti49_vacancies', range(26,32)),
                ('Ni49Ti51_vacancies', range(32,38)),
                ('Ni50Ti50_antisites', range(38,47)),
                ('Ni49Ti51_antisites', [*range(47,50), *range(53,56), *range(59,62)]),
                ('Ni51Ti49_antisites', [*range(50,53), *range(56,59), *range(62,65)]),
            ]
            comp = next((label for label, ids in mapping if number in ids), None)
            if comp is None: raise ValueError(f'Not a formation experiment: {name}')
            expected = 6 if number in range(38,41) or number in range(59,65) else 9
        else:
            m = re.search(r'^Composition: (Ni[\d.]+Ti[\d.]+)(?: \(before vacancies\))?[ \t]*$', content, re.M)
            if not m: raise ValueError(f'Missing composition: {name}')
            comp = m[1].replace('.', 'p')
            expected = 13
        if len(sims) != expected: raise ValueError(f'Expected {expected} simulations: {name}')
        groups[comp].append(manifest)
        small.append(manifest)
        for sim in sims:
            if sim in seen: raise ValueError(f'Duplicate simulation: {sim}')
            seen.add(sim)
            d = root/'simulations'/sim
            required = ['thermo.npz','trajectory.tar.gz','simulation_parameters.json','inputc','atoms_positions.data','log.lammps.gz','output.txt.gz','minimized_structure.data.gz']
            for filename in required:
                f = d/filename
                if not f.is_file() or f.is_symlink() or not f.stat().st_size: raise ValueError(f'Missing or empty: {f}')
                groups[comp].append(f)
                if filename in ('thermo.npz','simulation_parameters.json','inputc'): small.append(f)
            if list(d.glob('dump.NiTi.*')): raise ValueError(f'Unarchived snapshots: {sim}')
    print(f'{len(args.experiments)} experiments; {len(seen)} simulations')
    for comp, paths in sorted(groups.items()):
        print(f'{comp}.tar: {sum(x.stat().st_size for x in paths)/1e9:.3f} GB')
    if args.plan: return
    if args.upload == args.package_only or not args.staging_dir: p.error('Choose --upload or --package-only and specify --staging-dir')
    if args.upload and not args.deposit_id: p.error('--upload requires --deposit-id')
    token = os.environ['ZENODO_TOKEN'] if args.upload else None
    api = f'https://zenodo.org/api/deposit/depositions/{args.deposit_id}'
    def get(url):
        req = urllib.request.Request(url, headers={'Authorization': 'Bearer '+token})
        with urllib.request.urlopen(req, timeout=60) as r: return json.load(r)
    if args.upload:
        record = get(api)
        if record.get('submitted'): raise ValueError('Deposit already published')
        bucket = record['links']['bucket']
        if urllib.parse.urlparse(bucket).hostname != 'zenodo.org': raise ValueError('Unexpected bucket host')
    stage = args.staging_dir.resolve()
    stage.mkdir(parents=True, exist_ok=True)
    checksums = []
    def upload(path):
        if not args.upload: return digest(path, 'sha256')
        md5 = digest(path,'md5')
        sha = digest(path,'sha256')
        def matches():
            return any(f.get('key') == path.name and f.get('size') == path.stat().st_size and f.get('checksum') == 'md5:'+md5 for f in get(bucket)['contents'])
        if not matches():
            # Supply credentials through stdin rather than command-line arguments.
            config = 'header = "Authorization: Bearer '+token+'"\n'
            subprocess.run(['curl','--config','-','--fail','--show-error','--retry','3','--connect-timeout','30','--upload-file',str(path),bucket+'/'+urllib.parse.quote(path.name)],input=config,text=True,check=True)
        if not matches(): raise RuntimeError(f'Remote checksum/size mismatch: {path.name}')
        print(f'Verified: {path.name}',flush=True)
        return sha
    def archive(name, paths, mode):
        path = stage/name
        # Rebuild deterministically for uncompressed tar; retain originals always.
        tmp = stage/(name+'.partial')
        with tarfile.open(tmp,mode) as t:
            for f in sorted(paths): t.add(f,arcname=str(f.relative_to(root)),recursive=False)
        tmp.replace(path)
        sha = upload(path)
        checksums.append(f'{sha}  {name}')
        if args.upload: path.unlink()
    for comp, paths in sorted(groups.items()): archive(comp+'.tar',paths,'w')
    archive('thermodynamics.tar.gz',small,'w:gz')
    sums = stage/'SHA256SUMS.txt'
    sums.write_text('\n'.join(checksums)+'\n')
    upload(sums)
    print(f'Uploads verified. Review draft {args.deposit_id} on Zenodo; nothing published.' if args.upload else f'Archives and checksums saved in {stage}')

if __name__ == '__main__': main()
