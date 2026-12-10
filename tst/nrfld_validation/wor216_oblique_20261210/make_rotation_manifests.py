#!/usr/bin/env python3
"""Create Slurm batch manifests for the periodic near-30-degree orientation matrix."""
from __future__ import annotations

import argparse
from pathlib import Path

from run_rotation_matrix import configs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scope",choices=("cyclic","extra","all"),default="all")
    parser.add_argument("--n",type=int,choices=(32,64,128),required=True)
    parser.add_argument("--family",choices=("high","low","volume"),default="low")
    parser.add_argument("--batch-size",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    block=8 if args.n==64 else 16
    ranks=16 if args.n==64 else 32
    entries=[]
    for mode,lengths,normal,kind in configs(args.scope,args.family):
        ledger=int(kind!="uniform" and mode[normal-1]==0)
        entries.append(f"{'_'.join(str(v) for v in mode)}|{normal}|{args.n}|{kind}|"
                       f"{block}|{ranks}|{ledger}|{'_'.join(format(v,'g') for v in lengths)}")
    for index,start in enumerate(range(0,len(entries),args.batch_size)):
        path=args.out/f"n{args.n}_{args.family}_{args.scope}_{index:02d}.txt"
        path.write_text("\n".join(entries[start:start+args.batch_size])+"\n")
        print(path,len(entries[start:start+args.batch_size]))


if __name__=="__main__":
    main()
