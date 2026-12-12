#!/usr/bin/env python3
"""Analyze equal-cell-count root-N64 SMR layouts against saved uniform N128."""
import csv
import importlib.util
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ref',here/'analyze_highR_reference.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
out=here/'results'
uniform=Path('/home/kosuke/simulation/wor216_highR_varcoeff10_20261212/uniform')
raw=Path('/home/kosuke/simulation/wor216_error_focus_20261212')
r128=ref.uniform_array(uniform/'n128',128)
rows=[]
profiles={}
for placement in ('center','outer','transition'):
    for method in ('current','cellavg_pi'):
        directory=raw/f'n64_{placement}_{method}'
        assert (directory/'status.txt').read_text().strip()=='returncode=0'
        with h5py.File(sorted(directory.glob('*.fields.*.athdf'))[-1]) as h:
            levels=h['Levels'][:]
            assert len(levels)==7056 and set(levels)=={0,1}
            active_cells=len(levels)*512
            l1=l2=volume=0.;linf=0.;min_er=float('inf')
            x_integral=np.zeros(64)
            assert abs(float(h.attrs['Time'])-3e-7)<1e-14
            for b in range(len(levels)):
                er=np.asarray(h['user_out_var'][0,b])
                target=ref.average_to_block(r128,128,h,b)
                diff=er-target
                widths=[float(h[f'x{i}f'][b,1]-h[f'x{i}f'][b,0]) for i in (1,2,3)]
                v=np.prod(widths)
                l1+=float(np.abs(diff).sum()*v)
                l2+=float(np.square(diff).sum()*v)
                volume+=float(diff.size*v)
                linf=max(linf,float(np.abs(diff).max()))
                min_er=min(min_er,float(er.min()))
                xcenters=.5*(h['x1f'][b,1:]+h['x1f'][b,:-1])
                for i,xv in enumerate(xcenters):
                    x_integral[min(63,int(xv*64))]+=float(np.abs(diff[:,:,i]).sum()*v)
            assert abs(volume-3.0625)<1e-8
            profiles[(placement,method)]=x_integral/(1.75**2/64)
        log=(directory/'mpi-0.log').read_text()
        nr=[(s,int(n)) for s,n in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)',log)
            if s!='dt_zero_initialization']
        fg=[(int(n),float(res)) for n,res in re.findall(
            r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',log)]
        assert len(nr)==12 and all(s=='converged' for s,_ in nr)
        hist=np.loadtxt(next(directory.glob('*.hst')),comments='#')
        rows.append(dict(placement=placement,method=method,active_cells=active_cells,
                         meshblocks=len(levels),L1_vs_N128=l1/volume,
                         L2_vs_N128=(l2/volume)**.5,Linf_vs_N128=linf,
                         min_Er=min_er,
                         Newton=sum(n for _,n in nr),FGMRES=sum(n for n,_ in fg),
                         max_true_linear_residual=max(res for _,res in fg),
                         Er_relative_drift=float(np.max(abs(hist[:,11]-hist[0,11]))/abs(hist[0,11])),
                         retries=log.count('[NR_TANGENTIAL_FULL_RETRY]'),
                         wall_seconds_with_startup=float(re.search(r'wall_seconds=([0-9.]+)',
                             (directory/'time.txt').read_text()).group(1))))
with (out/'error_focus_n64_comparison_20261212.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,rows[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
with (out/'error_focus_n64_xprofile_20261212.csv').open('w',newline='') as stream:
    writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(['x']+[f'{p}_{m}' for p in ('center','outer','transition')
                           for m in ('current','cellavg_pi')])
    writer.writerows(zip((np.arange(64)+.5)/64,
                         *(profiles[(p,m)] for p in ('center','outer','transition')
                           for m in ('current','cellavg_pi'))))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
                     'legend.fontsize':8,'lines.linewidth':1.6,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(9.6,3.7))
for ax,key,label in zip(axes,('L1_vs_N128','FGMRES'),
                        ('Volume-weighted $E_r$ $L_1$ vs uniform N128',
                         'Total FGMRES iterations / 12 steps')):
    x=np.arange(3);w=.33
    for method,offset,color in [('current',-w/2,'#888888'),('cellavg_pi',w/2,'#d17625')]:
        vals=[next(r[key] for r in rows if r['placement']==p and r['method']==method)
              for p in ('center','outer','transition')]
        ax.bar(x+offset,vals,width=w,color=color,
               label='Current' if method=='current' else 'Cell-average Pi')
    if key=='L1_vs_N128':
        r64=ref.uniform_array(uniform/'n64',64)
        coarse=ref.compare(uniform/'n64',r64,r128,'N64')['L1_vs_N128']
        ax.axhline(coarse,color='k',ls=':',label='Uniform N64')
    ax.set_xticks(x,['Center','Outer','Transition bands'])
    ax.set_ylabel(label);ax.grid(axis='y',alpha=.2);ax.legend()
fig.tight_layout()
for ext in ('png','pdf'):
    fig.savefig(out/f'figure_error_focus_n64_20261212.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9.6,3.8),sharey=True)
x=(np.arange(64)+.5)/64
for ax,method in zip(axes,('current','cellavg_pi')):
    for p,color in [('center','#3e78af'),('outer','#d17625'),('transition','#308650')]:
        ax.plot(x,profiles[(p,method)],color=color,label=p)
    for xv in (.25,.75): ax.axvline(xv,color='0.5',ls=':',lw=.8)
    for xv in (.125,.375,.625,.875): ax.axvline(xv,color='#308650',ls=':',lw=.6,alpha=.6)
    ax.set(xlabel='x',yscale='log',
           title='Current' if method=='current' else 'Cell-average Pi')
    ax.grid(alpha=.2)
    ax.legend()
axes[0].set_ylabel('Mean absolute $E_r$ error in each 1/64 x bin')
fig.tight_layout()
for ext in ('png','pdf'):
    fig.savefig(out/f'figure_error_focus_n64_spatial_20261212.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
for r in rows: print(r)
