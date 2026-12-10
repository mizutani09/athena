#!/usr/bin/env python3
"""Build retry lists from successful run metadata, preserving failed attempts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifests',type=Path,required=True)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--uniform-ranks',type=int,default=32)
    parser.add_argument('--batch-size',type=int,default=2)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    completed=set()
    for path in a.runs.glob('*/command.json'):
        info=json.loads(path.read_text())
        if info.get('returncode')==0:
            completed.add((tuple(info['mode']),tuple(info['lengths']),
                           int(info['slab_normal']),int(info['root_n']),info['kind']))
    missing=[]
    for manifest in sorted(a.manifests.glob('n64_volume_all_*.txt')):
        for line in manifest.read_text().splitlines():
            if not line or line.startswith('#'):continue
            mode,normal,n,kind,block,ranks,ledger,lengths=line.split('|')
            key=(tuple(map(int,mode.split('_'))),tuple(map(float,lengths.split('_'))),
                 int(normal),int(n),kind)
            if key in completed:continue
            if kind=='uniform':ranks=str(a.uniform_ranks)
            missing.append('|'.join((mode,normal,n,kind,block,ranks,ledger,lengths)))
    for i in range(0,len(missing),a.batch_size):
        (a.out/f'retry_{i//a.batch_size:02d}.txt').write_text(
            '\n'.join(missing[i:i+a.batch_size])+'\n')
    print(f'successful unique cases={len(completed)} missing={len(missing)} '
          f'retry files={(len(missing)+a.batch_size-1)//a.batch_size}')


if __name__=='__main__':main()
