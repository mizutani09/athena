#!/usr/bin/env python3
"""Read initial-stage Athena face CSV and compare owner/ghost and analytic truth."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def closure(r):
    lam = (2+r)/(6+3*r+r*r)
    return lam, (3-lam-(lam*r)**2)/2


def key(row):
    return (int(row['dir']),) + tuple(round(float(row[a]) % 1.0, 12)
                                      for a in ('x','y','z'))


def load(root, layout, method):
    rows=[]
    for path in sorted((root/f'{layout}_{method}'/'faces').glob('face_gid*.csv')):
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f'missing face CSV: {layout} {method}')
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    summary=[]
    for method in ('A','B','C','D','D_normal_only'):
        one=load(args.root,'one',method)
        one_by_key={key(r):r for r in one}
        for layout, rows in [('one',one),('split',load(args.root,'split',method)),
                             ('split8',load(args.root,'split8',method))]:
            grouped=defaultdict(list)
            for r in rows: grouped[key(r)].append(r)
            for axis in (0,1,2):
                for coeff in ('lambda','zeta'):
                    for side in ('L','R'):
                        col=f'{coeff}_{side}'
                        for region in ('all','block_face'):
                            errors=[]; partition=[]
                            for r in rows:
                                if int(r['dir']) != axis: continue
                                kk=key(r)
                                # In split layout, physical interfaces at 0, 0.5.
                                boundary=kk[axis+1] in (0.0,0.5)
                                if region=='block_face' and not boundary: continue
                                x,y=kk[1],kk[2]
                                lam,zeta=closure(3*abs(math.cos(2*math.pi*(3*x+4*y)+0.31)))
                                errors.append(abs(float(r[col])-(lam if coeff=='lambda' else zeta)))
                                if layout!='one':
                                    partition.append(abs(float(r[col])-float(one_by_key[kk][col])))
                            if not errors: continue
                            shared=[]; same_rank=[]; other_rank=[]
                            if layout!='one':
                                for kk, pair in grouped.items():
                                    if kk[0]!=axis or len(pair)!=2: continue
                                    if region=='block_face' and kk[axis+1] not in (0.0,0.5): continue
                                    diff=abs(float(pair[0][col])-float(pair[1][col]))
                                    shared.append(diff)
                                    (same_rank if pair[0]['rank']==pair[1]['rank']
                                     else other_rank).append(diff)
                            summary.append(dict(method=method,layout=layout,
                                                axis='xyz'[axis],coefficient=coeff,
                                                side=side,region=region,count=len(errors),
                                                L1=sum(errors)/len(errors),Linf=max(errors),
                                                split_vs_one_max=max(partition,default=0),
                                                shared_max=max(shared,default=0),
                                                same_rank_max=max(same_rank,default=0),
                                                other_rank_max=max(other_rank,default=0),
                                                shared_pairs=len(shared),
                                                same_rank_pairs=len(same_rank),
                                                other_rank_pairs=len(other_rank)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0].keys(),lineterminator='\n')
        writer.writeheader(); writer.writerows(summary)
    print(f'wrote {len(summary)} summary rows: {args.output}')
    for r in summary:
        if (r['layout']!='one' and r['axis']=='x' and r['region']=='block_face'
            and r['coefficient']=='lambda' and r['side']=='L'):
            print(r['layout'],r['method'],f"L1={r['L1']:.8g}",
                  f"shared={r['shared_max']:.3g}",
                  f"other_rank={r['other_rank_max']:.3g}",
                  f"split_vs_one={r['split_vs_one_max']:.3g}")


if __name__=='__main__': main()
