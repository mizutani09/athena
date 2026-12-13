#!/usr/bin/env python3
"""Plot the location scan and the selectively guarded interpolation."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
out=here/'results'
rows=list(csv.DictReader((out/'guard_gaussian_periodic_scan_20261213.csv').open()))
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
                     'mathtext.fontset':'stix','font.size':10,'axes.labelsize':11,
                     'axes.titlesize':11,'legend.fontsize':9,'pdf.fonttype':42})
cases=sorted(set(r['case'].split('_w')[0] for r in rows))
fig,axs=plt.subplots(2,1,figsize=(12,6.4),sharex=True,constrained_layout=True)
for width,color,marker,offset in [('02','#1f77b4','o',-.13),('04','#d97706','s',.13)]:
    for i,case in enumerate(cases):
        name=f'{case}_w{width}'
        pick={r['mode']:r for r in rows if r['case']==name}
        if not all(m in pick for m in ('current','guard')): continue
        a,b=pick['current'],pick['guard']
        if a['returncode']=='0' and b['returncode']=='0':
            if float(a['L1']) >= 1e-12:
                ratio=float(b['L1'])/float(a['L1'])
                axs[0].plot(i+offset,ratio,marker,color=color,ms=5)
            else:
                axs[0].plot(i+offset,1.32,marker='D',color='.5',ms=4)
        fallback=float(b['initial_guard_fallback_faces'])/float(b['initial_interface_subfaces'])
        axs[1].plot(i+offset,fallback,marker,color=color,ms=5)
        if 'high' in pick and pick['high']['returncode']!='0':
            axs[0].plot(i+offset,1.38,'x',color=color,ms=5)
axs[0].axhline(1,color='.35',lw=.8,ls='--')
axs[0].set(ylabel=r'$L_1$(guard) / $L_1$(current)',ylim=(0.5,1.47),
           title='Positive Gaussian at central-cube faces, edges, corners and controls')
axs[0].text(.01,.95,'× at 1.38: unguarded high-order run failed',transform=axs[0].transAxes,
            va='top',fontsize=9)
axs[0].text(.01,.86,r'$\diamond$ at 1.32: current $L_1 < 10^{-12}$; ratio omitted',
            transform=axs[0].transAxes,va='top',fontsize=9)
axs[1].set(ylabel='Fraction of initial subfaces selecting current stencil',ylim=(-.002,.085),
           xlabel='Gaussian center relative to the refined cube')
axs[1].set_xticks(range(len(cases)),[c.replace('_','\n') for c in cases])
for ax in axs: ax.grid(alpha=.2)
axs[0].plot([],[],color='#1f77b4',marker='o',ls='',label='width 0.02')
axs[0].plot([],[],color='#d97706',marker='s',ls='',label='width 0.04')
axs[0].legend(frameon=False,loc='lower right')
for fmt in ('pdf','png'):
    fig.savefig(out/f'guard_gaussian_scan_20261213.{fmt}',dpi=180)
plt.close(fig)

fig,ax=plt.subplots(figsize=(12,4.2),constrained_layout=True)
for width,color,offset in [('02','#1f77b4',-.12),('04','#d97706',.12)]:
    for i,case in enumerate(cases):
        pick={r['mode']:r for r in rows if r['case']==f'{case}_w{width}'}
        for mode,marker,alpha in [('current','o',.65),('guard','s',1.)]:
            if mode in pick and pick[mode]['returncode']=='0':
                ax.plot(i+offset,float(pick[mode]['L1']),marker=marker,
                        color=color,alpha=alpha,ms=5)
ax.set_yscale('log')
ax.set_xticks(range(len(cases)),[c.replace('_','\n') for c in cases])
ax.set(xlabel='Gaussian center relative to the refined cube',
       ylabel=r'Volume-weighted $L_1$ vs uniform $N=64$',
       title='Absolute solution error by Gaussian location')
ax.grid(alpha=.2,which='both')
for color,label in [('#1f77b4','width 0.02'),('#d97706','width 0.04')]:
    ax.plot([],[],color=color,marker='o',ls='',label=label)
for marker,label in [('o','current'),('s','guard')]:
    ax.plot([],[],color='.4',marker=marker,ls='',label=label)
ax.legend(frameon=False,ncol=4)
for fmt in ('pdf','png'):
    fig.savefig(out/f'guard_gaussian_absolute_errors_20261213.{fmt}',dpi=180)
plt.close(fig)

fig=plt.figure(figsize=(7.5,5.5),constrained_layout=True)
ax=fig.add_subplot(111,projection='3d')
for x in (.25,.75):
    for y in (.25,.75): ax.plot([x,x],[y,y],[.25,.75],color='.5',lw=.8)
    for z in (.25,.75): ax.plot([x,x],[.25,.75],[z,z],color='.5',lw=.8)
for y in (.25,.75):
    for z in (.25,.75): ax.plot([.25,.75],[y,y],[z,z],color='.5',lw=.8)
for case in cases:
    pick=next((r for r in rows if r['case']==f'{case}_w02'),None)
    if pick is None: continue
    x,y,z=(float(pick[f'center_{a}']) for a in 'xyz')
    ax.scatter(x,y,z,color='#1f77b4' if 'face' in case else '#d97706',s=22)
    if case in ('center','face_in','face_on','face_out','edge_on','corner_on'):
        ax.text(x,y,z,case,fontsize=8)
ax.set(xlabel='$x$',ylabel='$y$',zlabel='$z$',xlim=(0,1),ylim=(0,1),zlim=(0,1),
       title='Gaussian centers and central refined cube')
for fmt in ('pdf','png'):
    fig.savefig(out/f'guard_gaussian_setup_20261213.{fmt}',dpi=180)
plt.close(fig)
