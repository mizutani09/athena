#!/usr/bin/env python3
"""Compare identical physical Godunov faces before flux correction."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

cols=('mass','mom1','mom2','mom3','gas_total_energy','radiation_transport')

def key(row):
    return (int(row['dir']),)+tuple(round(float(row[a])%1.0,12)
                                     for a in ('x','y','z'))

def load(root,layout,method):
    out=[]
    for p in sorted((root/f'{layout}_{method}'/'faces').glob('flux_gid*.csv')):
        with p.open() as f: out.extend(csv.DictReader(f))
    if not out: raise RuntimeError(f'No flux CSV: {layout} {method}')
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    result=[]
    for method in ('A','B','C','D','D_normal_only'):
        single={key(r):r for r in load(args.root,'one',method)}
        for layout in ('split','split8'):
            grouped=defaultdict(list)
            for r in load(args.root,layout,method): grouped[key(r)].append(r)
            for axis in range(3):
                for col in cols:
                    for rank_type in ('same','other','all'):
                        shared=[]; partition=[]
                        for k,pair in grouped.items():
                            if k[0]!=axis or len(pair)!=2: continue
                            is_same=pair[0]['rank']==pair[1]['rank']
                            if rank_type=='same' and not is_same: continue
                            if rank_type=='other' and is_same: continue
                            shared.append(abs(float(pair[0][col])-float(pair[1][col])))
                            partition.extend(abs(float(r[col])-float(single[k][col]))
                                             for r in pair)
                        result.append(dict(method=method,layout=layout,axis='xyz'[axis],
                                           quantity=col,rank_type=rank_type,
                                           pair_count=len(shared),shared_max=max(shared,default=0),
                                           split_vs_one_max=max(partition,default=0)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(result)
    for r in result:
        if r['quantity'] in ('mass','radiation_transport') and r['rank_type']=='all':
            print(r['method'],r['layout'],r['axis'],r['quantity'],r['pair_count'],
                  r['shared_max'],r['split_vs_one_max'])

if __name__=='__main__':main()
