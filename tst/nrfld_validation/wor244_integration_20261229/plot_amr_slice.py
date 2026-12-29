#!/usr/bin/env python3
"""Rasterize active AMR leaf cells and show the early case-3 difference."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from analyze_pulse import load

HERE=Path(__file__).resolve().parent


def raster(tag):
    q,levels,locations,time,root=load(tag)
    fine=root*2
    out=np.full((q.shape[0],fine,fine,fine),np.nan)
    for ib,(level,(lx,ly,lz)) in enumerate(zip(levels,locations)):
        ratio=2//(2**int(level))
        cell=np.repeat(np.repeat(np.repeat(q[:,ib],ratio,axis=1),
                                        ratio,axis=2),ratio,axis=3)
        size=cell.shape[1]
        out[:,lz*size:(lz+1)*size,
              ly*size:(ly+1)*size,lx*size:(lx+1)*size]=cell
    assert np.all(np.isfinite(out))
    return out,time


def main():
    a,t0=raster('amr_N32_case0_rep1')
    b,t1=raster('amr_N32_case3_rep1')
    assert t0==t1
    k=a.shape[1]//2
    a=a[5,k];b=b[5,k];diff=b-a
    fig,axs=plt.subplots(1,3,figsize=(12.0,3.6))
    extent=(-32,32,-32,32)
    vmin=min(a.min(),b.min());vmax=max(a.max(),b.max())
    for ax,field,title in zip(axs[:2],[a,b],['case 0','case 3']):
        im=ax.imshow(field,origin='lower',extent=extent,cmap='viridis',
                     vmin=vmin,vmax=vmax,interpolation='nearest')
        fig.colorbar(im,ax=ax,shrink=.8,label='$E_r$')
        ax.set_title(title)
    amplitude=max(abs(diff.min()),abs(diff.max()))
    im=axs[2].imshow(diff,origin='lower',extent=extent,cmap='coolwarm',
                     norm=TwoSlopeNorm(vcenter=0,vmin=-amplitude,vmax=amplitude),
                     interpolation='nearest')
    fig.colorbar(im,ax=axs[2],shrink=.8,label='$E_r^{(3)}-E_r^{(0)}$')
    axs[2].set_title('case 3 minus case 0')
    for ax in axs:
        rect=plt.Rectangle((-16,-16),32,32,fill=False,
                           color='white' if ax!=axs[2] else 'black',lw=.8)
        ax.add_patch(rect)
        ax.set(xlabel='$x_1$',ylabel='$x_2$',xlim=(-32,32),ylim=(-32,32))
    fig.suptitle(f'Fixed AMR, $x_3=0$, $t={t0:g}$ (one step)')
    fig.tight_layout()
    fig.savefig(HERE/'amr_slice_case0_vs3.pdf')
    fig.savefig(HERE/'amr_slice_case0_vs3.png',dpi=190)
    print('difference range',float(diff.min()),float(diff.max()))


if __name__=='__main__':main()
