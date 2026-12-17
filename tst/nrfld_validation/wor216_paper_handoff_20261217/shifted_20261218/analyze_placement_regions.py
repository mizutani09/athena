#!/usr/bin/env python3
"""Measure where the error goes when the fixed refinement cube is translated."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from analyze_shifted import POSITIONS, reference
from diagnose_error_regions import analyze

ORIGINAL=((.25,.75),)*3
MOVED={
    'face':((0.,.5),(.25,.75),(.25,.75)),
    'coarse':((0.,.5),(.25,.75),(.25,.75)),
    'diagonal':((.125,.625),(.375,.875),(.125,.625)),
    'corner':((0.,.5),(0.,.5),(0.,.5)),
}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    rows=[]
    for pos in MOVED:
        refs={n:reference(12,n,POSITIONS[pos]) for n in (32,64,128)}
        for grid in ('s32','s64'):
            root_n=32 if grid=='s32' else 64
            for method,bounds in (('control',ORIGINAL),('moved',MOVED[pos])):
                path=next((args.root/'runs'/f'{pos}_{grid}_{method}_r1').glob('*.fields.00001.athdf'))
                row=analyze(path,refs,root_n,bounds)
                rows.append(dict(position=pos,grid=grid,method=method,**row))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    for row in rows:
        print(row['position'],row['grid'],row['method'],
              'coarse_error_share',row['L1_share_coarse_far']+row['L1_share_coarse_band'],
              'coarse_contrast_share',(row['contrast_mass_coarse_far']+row['contrast_mass_coarse_band'])/
              sum(row['contrast_mass_'+k] for k in ('coarse_far','coarse_band','fine_band','fine_far')))


if __name__=='__main__':main()
