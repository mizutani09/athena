#!/usr/bin/env python3
"""Sample the accepted collapse opacity table along measured same-cell rho-T points."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EXPECTED_TABLE_SHA='d92fc783ad12b89fa602fbbcb1e86243e63a2a728f661e39535fa633705da377'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bilinear(logrho,logt,lr,lt,table):
    if not (lr[0] <= logrho <= lr[-1] and lt[0] <= logt <= lt[-1]):
        raise ValueError('trajectory outside table range')
    i=np.clip(np.searchsorted(lr,logrho)-1,0,len(lr)-2)
    j=np.clip(np.searchsorted(lt,logt)-1,0,len(lt)-2)
    a=(logrho-lr[i])/(lr[i+1]-lr[i]);b=(logt-lt[j])/(lt[j+1]-lt[j])
    return float((1-a)*(1-b)*table[i,j]+a*(1-b)*table[i+1,j]
                 +(1-a)*b*table[i,j+1]+a*b*table[i+1,j+1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table',type=Path,required=True)
    p.add_argument('--track',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if sha(a.table)!=EXPECTED_TABLE_SHA: raise ValueError('unexpected opacity table bytes')
    with h5py.File(a.table) as h:
        lr=h['axes/log10_density'][:];lt=h['axes/log10_temperature'][:]
        kp=h['kappa/log10_planck'][:];kr=h['kappa/log10_rosseland'][:]
    rows=[]
    for source in csv.DictReader(a.track.open()):
        if not source['T_at_rho_max_K']:continue
        rho=float(source['rho_max_g_cm3']);T=float(source['T_at_rho_max_K'])
        if not (math.isfinite(rho) and math.isfinite(T) and rho>0 and T>0):continue
        lp=bilinear(math.log10(rho),math.log10(T),lr,lt,kp)
        lR=bilinear(math.log10(rho),math.log10(T),lr,lt,kr)
        rows.append(dict(cycle=int(source['cycle']),rho_g_cm3=rho,T_K=T,
                         kappa_P_cm2_g=10**lp,kappa_R_cm2_g=10**lR,
                         source=source['source']))
    rows.sort(key=lambda r:r['cycle'])
    with (a.out/'wor192_collapse_opacity_track.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    around=[r for r in rows if 1000<=r['T_K']<=2200]
    mid=min(rows,key=lambda r:abs(r['T_K']-1500))
    fixed=[]
    for T in np.geomspace(800,2600,280):
        lp=bilinear(math.log10(mid['rho_g_cm3']),math.log10(T),lr,lt,kp)
        lR=bilinear(math.log10(mid['rho_g_cm3']),math.log10(T),lr,lt,kr)
        fixed.append((T,10**lp,10**lR))
    with (a.out/'wor192_fixed_rho_opacity.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['T_K','kappa_P_cm2_g','kappa_R_cm2_g']);w.writerows(fixed)
    plt.rcParams.update({'font.family':'serif','font.size':11,'axes.linewidth':1,
                         'lines.linewidth':1.5,'lines.markersize':4})
    fig,ax=plt.subplots(1,2,figsize=(9,3.6),constrained_layout=True)
    pts=ax[0].scatter([r['rho_g_cm3'] for r in around],[r['T_K'] for r in around],
                      c=np.log10([r['kappa_R_cm2_g'] for r in around]),s=15,cmap='viridis')
    fig.colorbar(pts,ax=ax[0],label=r'$\log_{10}\kappa_R$')
    ax[0].set(xscale='log',xlabel=r'$\rho_{\max}$ [g cm$^{-3}$]',ylabel=r'$T(\rho_{\max})$ [K]')
    ax[1].loglog([r['T_K'] for r in around],[r['kappa_P_cm2_g'] for r in around],'.',label=r'$\kappa_P$ on track')
    ax[1].loglog([r['T_K'] for r in around],[r['kappa_R_cm2_g'] for r in around],'.',label=r'$\kappa_R$ on track')
    ax[1].loglog([r[0] for r in fixed],[r[2] for r in fixed],'-',lw=1,label=r'$\kappa_R$ fixed $\rho$')
    ax[1].axvline(1500,color='0.5',ls=':',lw=1)
    ax[1].set(xlabel='$T$ [K]',ylabel=r'Opacity [cm$^2$ g$^{-1}$]')
    ax[1].legend(frameon=False,fontsize=8)
    fig.savefig(a.out/'wor192_dust_opacity_track.pdf')
    fig.savefig(a.out/'wor192_dust_opacity_track.png',dpi=180)
    print('rows',len(rows),'near1500',mid)
    for T in (1200,1400,1500,1600,1800):
        lR=bilinear(math.log10(mid['rho_g_cm3']),math.log10(T),lr,lt,kr)
        print('fixed_rho_T',T,'kR',10**lR)


if __name__=='__main__':main()
