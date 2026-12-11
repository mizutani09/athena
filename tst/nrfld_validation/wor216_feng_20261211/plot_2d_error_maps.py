#!/usr/bin/env python3
"""Plot matched signed error fields for the independent 2D slab operator."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

from feng_2d_slab_helmholtz import METHODS,LY,solve

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
N=64


def main()->None:
    maps=[]
    metrics=[]
    for method in METHODS:
        field=OUT/f'helmholtz_2d_{method}_n{N}_cells.csv'
        row=solve(N,method,'cell_average',field_csv=field)
        metrics.append(row)
        with field.open(newline='') as stream:
            cells=list(csv.DictReader(stream))
        image=np.full((2*N,round(2*LY*N)),np.nan)
        for cell in cells:
            width=float(cell['width'])
            ix=round((float(cell['x'])-width/2)*2*N)
            iy=round((float(cell['y'])-width/2)*2*N)
            size=round(width*2*N)
            image[ix:ix+size,iy:iy+size]=float(cell['signed_error'])
        if np.isnan(image).any():
            raise ValueError(f'incomplete map for {method}')
        maps.append(image)
    maxerror=max(float(np.max(abs(image))) for image in maps)
    norm=SymLogNorm(linthresh=maxerror/1000,vmin=-maxerror,vmax=maxerror,base=10)
    fig,axs=plt.subplots(2,3,figsize=(11,7.2),sharex=True,sharey=True,
                         constrained_layout=True)
    mesh=None
    for ax,method,image in zip(axs.flat,METHODS,maps):
        mesh=ax.imshow(image.T,origin='lower',extent=(0,1,0,LY),
                       cmap='RdBu_r',norm=norm,interpolation='nearest',
                       aspect='equal')
        for x in (.25,.75):ax.axvline(x,color='black',lw=.8,ls='--')
        ax.set_title(method.replace('_',' '),fontsize=10)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
    fig.colorbar(mesh,ax=axs.ravel().tolist(),shrink=.75,
                 label='Numerical − analytic cell-average solution')
    fig.suptitle('Independent 2D Helmholtz, root N=64, finest N=128',fontsize=11)
    fig.savefig(OUT/'figure_2d_signed_error_maps.pdf')
    fig.savefig(OUT/'figure_2d_signed_error_maps.png',dpi=180)
    plt.close(fig)

    with (OUT/'helmholtz_2d_regional_errors.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(('method','region','volume_fraction','regional_L1',
                         'contribution_to_global_L1'))
        for method in METHODS:
            with (OUT/f'helmholtz_2d_{method}_n{N}_cells.csv').open(newline='') as data:
                cells=list(csv.DictReader(data))
            volume=np.array([float(c['volume']) for c in cells])
            error=np.array([abs(float(c['signed_error'])) for c in cells])
            x=np.array([float(c['x']) for c in cells])
            labels=np.array([c['region'] for c in cells])
            total=float(volume.sum())
            for region,mask in (
                ('all',np.ones(len(cells),dtype=bool)),
                ('coarse',labels=='coarse'),('fine',labels=='fine'),
                ('interface_band',np.minimum(abs(x-.25),abs(x-.75))<=2/N),
                ('away_from_interface',
                 np.minimum(abs(x-.25),abs(x-.75))>2/N)):
                local=float(volume[mask].sum())
                writer.writerow((method,region,local/total,
                                 float(np.dot(volume[mask],error[mask])/local),
                                 float(np.dot(volume[mask],error[mask])/total)))
    print('2D signed maps and regional CSV written')


if __name__=='__main__':main()
