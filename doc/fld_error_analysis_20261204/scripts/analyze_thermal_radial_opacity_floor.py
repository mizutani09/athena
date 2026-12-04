#!/usr/bin/env python3
"""Compare LTE radial face-stencil runs with and without Rosseland floor."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contour(radius,temp):
    j=np.flatnonzero((temp[:-1]>=10)&(temp[1:]<10))
    if len(j)==0:return None
    i=int(j[-1])
    return float(radius[i]+(10-temp[i])*(radius[i+1]-radius[i])/(temp[i+1]-temp[i]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();root=a.out
    rows={}
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for width in [6.25,3.125,1.5625,.78125,.390625,.1953125,.09765625]:
        stem=f'{width:g}'
        path0=root/f'thermal_radial_face_dt_quarter_dr{stem}.npz'
        path1=root/f'thermal_radial_face_opacity_floor_dr{stem}.npz'
        a0=np.load(path0);a1=np.load(path1)
        radius=a0['radius_cm'];initial=a0['initial'];ref=a0['reference']
        no=a0['athena_like_face'];floor=a1['athena_like_face']
        assert np.array_equal(initial,a1['initial']) and np.array_equal(ref,a1['reference'])
        edges=np.arange(len(radius)+1)*width
        vol=4*math.pi*(edges[1:]**3-edges[:-1]**3)/3
        den=float(np.sum((ref-1)*vol))
        l1=lambda x,y:float(np.sum(abs(x-y)*vol)/den)
        rows[stem]={"dr_cm":width,"dt_s":2.5e-10,
                    "no_floor_profile_sha256":sha(path0),"floor_profile_sha256":sha(path1),
                    "floor_minus_no_floor_L1":l1(floor,no),
                    "no_floor_to_clipped_similarity_L1":l1(no,ref),
                    "floor_to_clipped_similarity_L1":l1(floor,ref),
                    "no_floor_10K_interpolated_front_cm":contour(radius,no),
                    "floor_10K_interpolated_front_cm":contour(radius,floor),
                    "maximum_pointwise_floor_effect_K":float(np.max(abs(floor-no)))}
        if width in (6.25,1.5625,.390625):
            axes[0].plot(radius,no-ref,label=f'no floor dr={stem}')
            axes[0].plot(radius,floor-ref,ls='--',label=f'floor dr={stem}')
            axes[1].plot(radius,floor-no,label=f'dr={stem}')
    for ax in axes:
        ax.axhline(0,color='black',lw=.7);ax.set_xlim(48,65);ax.grid(alpha=.25)
        ax.legend(fontsize=6,ncol=2)
    axes[0].set_ylabel('radial LTE residual (K)')
    axes[1].set(xlabel='radius (cm)',ylabel='floor minus no floor (K)')
    fig.savefig(root/'thermal_radial_opacity_floor_comparison.png',dpi=180)
    (root/'thermal_radial_opacity_floor_comparison_results.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
