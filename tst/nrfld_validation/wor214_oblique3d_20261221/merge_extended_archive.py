#!/usr/bin/env python3
"""Merge the XD compact high-resolution archive into the local 3D run mirror."""
import argparse
import csv
import io
import shutil
import tarfile
from pathlib import Path


def merge(archive: Path, mirror: Path, expected: int = 20) -> int:
    with tarfile.open(archive, 'r:gz') as tar:
        table=tar.extractfile('extended_completed.csv')
        if table is None:raise ValueError('missing extended_completed.csv')
        rows=list(csv.DictReader(io.TextIOWrapper(table,encoding='utf-8')))
        if len(rows)!=expected:
            raise ValueError(f'expected {expected} completed high-resolution runs, found {len(rows)}')
        names={r['run'] for r in rows}
        if len(names)!=len(rows):raise ValueError('duplicate run name in archive')
        if any(int(r['n'])<768 or r['mode'] not in ('fast','slow') for r in rows):
            raise ValueError('archive contains an unexpected science run')
        for name in names:
            if f'runs/{name}/complete.txt' not in tar.getnames():
                raise ValueError(f'missing completion marker for {name}')
        for member in tar.getmembers():
            path=Path(member.name)
            if not member.isfile() or len(path.parts)!=3 or path.parts[0]!='runs' or path.parts[1] not in names:
                continue
            source=tar.extractfile(member)
            if source is None:raise ValueError(f'cannot extract {member.name}')
            dest=mirror/path.parts[1]/path.parts[2]
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('wb') as f:shutil.copyfileobj(source,f)
    summary=mirror/'summary.csv'
    old=list(csv.DictReader(summary.open())) if summary.exists() else []
    fields=list(rows[0])
    if old and list(old[0])!=fields:raise ValueError('summary columns differ')
    merged={r['run']:r for r in old}
    merged.update({r['run']:r for r in rows})
    with summary.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(sorted(merged.values(),key=lambda r:r['run']))
    return len(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('--mirror',type=Path,default=Path('/home/kosuke/simulation/wor214_oblique3d_runs_20261221'))
    p.add_argument('--expected',type=int,default=20)
    a=p.parse_args()
    print('merged',merge(a.archive,a.mirror,a.expected),'high-resolution runs')
