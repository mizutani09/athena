#!/usr/bin/env python3
"""Apply the same stationarity rule at 0.060/0.065/0.070 s."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import analyze_late_window as base
from wor224_analyze_mach2 import point, RGAS

HERE=Path(__file__).resolve().parent
SECOND=base.ROOT/'wor224_mach2_late_20261210/second_job361465'
OUT=HERE/'results_late_window2'


def main():
 OUT.mkdir(exist_ok=True)
 if not (SECOND/'complete.txt').exists():raise ValueError('second window incomplete')
 original=list(csv.DictReader((base.OUT/'wor224_mach2_late_timeseries.csv').open()))
 ref=base.reference(base.REF)
 rows=[];summary=[]; histories=[];manifest={}
 for case in base.ORIGINAL:
  prior=[r for r in original if r['case']==case]
  if len(prior)!=3:raise ValueError(case)
  late=SECOND/case
  if not (late/'complete.txt').exists():raise ValueError('case incomplete '+case)
  hdfs=sorted((late/'output').glob('*.uov_x.*.athdf'))
  if len(hdfs)!=2:raise ValueError((case,hdfs))
  new=[base.metrics(p,ref,case) for p in hdfs]
  if not np.allclose([r['time_s'] for r in new],[.065,.07],atol=5e-6):
   raise ValueError('second times '+case)
  for r in prior:
   rows.append({k:float(v) if k not in ('case','hdf_sha256','hdf_path') else v
                for k,v in r.items()})
  rows.extend(new)
  a=rows[-3:]
  def rr(key):
   v=np.array([r[key] for r in a]);return float(np.ptp(v)/np.median(v))
  checks={'Tpeak_range_rel':rr('Tgas_peak_K'),
          'shock_span_cells':float(np.ptp([r['shock_x_cm'] for r in a])/a[0]['cell_width_cm']),
          'Tgas_L1_range_rel':rr('Tgas_local_cell_L1'),
          'Erad_L1_range_rel':rr('Erad_wide_cell_L1')}
  checks['stationary_by_declared_rule']=(checks['Tpeak_range_rel']<=.002 and
   checks['shock_span_cells']<=1 and checks['Tgas_L1_range_rel']<=.05 and
   checks['Erad_L1_range_rel']<=.02)
  summary.append({'case':case,**checks})
  hist=np.loadtxt(next((late/'output').glob('*.hst')))
  if hist.ndim!=2 or hist.shape[1]<22:raise ValueError('bad history '+case)
  for line in hist:histories.append({'case':case,'time_s':line[0],
    'Tgas_max_K':line[10],'history_shock_x_cm':line[21]})
  manifest[case]={'input_sha':base.sha(late/'input.used'),
    'restart_sha':(late/'restart.sha256').read_text().split()[0],
    'solver':base.solver(late/'stdout.log'),
    'wall_resource':(late/'resources.txt').read_text()}
 for name,data in (('wor224_mach2_timeseries_0p05_0p07.csv',rows),
                   ('wor224_mach2_stationarity_0p06_0p07.csv',summary),
                   ('wor224_mach2_history_0p06_0p07.csv',histories)):
  with (OUT/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
   w.writeheader();w.writerows(data)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,
  'axes.labelsize':19,'xtick.labelsize':16,'ytick.labelsize':16,
  'lines.linewidth':2,'lines.markersize':7,'axes.linewidth':1.2,
  'pdf.fonttype':42})
 fig,axs=plt.subplots(3,2,figsize=(14,14),layout='constrained')
 colors={'2':'#333333','3':'#1b9e77','3f':'#d95f02'}
 keys=(('Tgas_peak_K',r'Peak $T_{\rm gas}$ [K]'),
       ('shock_x_cm','Shock position [cm]'),
       ('Tgas_local_cell_L1',r'Local $T_{\rm gas}$ cell-average $L_1$'),
       ('Erad_wide_cell_L1',r'Broad $E_{\rm rad}$ cell-average $L_1$'),
       ('Tgas_peak_x_aligned_cm',r'Peak $T_{\rm gas}$ offset from shock [cm]'))
 for nx in (256,512):
  for order in ('2','3','3f'):
   case=f'n{nx}_x{order}';a=[r for r in rows if r['case']==case]
   for ax,(key,_) in zip(axs.flat,keys):
    ax.plot([r['time_s'] for r in a],[r[key] for r in a],
     color=colors[order],ls='-' if nx==512 else '--',marker='o',
     label=f'N{nx} xorder={order}')
 for ax,(_,ylabel) in zip(axs.flat,keys):
  ax.set(xlabel='Time [s]',ylabel=ylabel,xticks=(.05,.055,.06,.065,.07))
  ax.grid(alpha=.2)
  ax.axvline(.06,color='0.6',lw=1)
 axs[0,0].legend(frameon=False,fontsize=12,ncol=2)
 axs[2,1].axis('off')
 fig.savefig(OUT/'wor224_mach2_late_0p05_0p07.pdf',metadata={'CreationDate':None})
 fig.savefig(OUT/'wor224_mach2_late_0p05_0p07.png',dpi=120)
 plt.close(fig)
 fig,axs=plt.subplots(2,2,figsize=(14,10),layout='constrained',sharex=True)
 xr=np.linspace(-50,100,1500)
 rr=point(ref,'rho_g_cm3',xr);pr=point(ref,'p_dyn_cm2',xr)
 for row,time in enumerate((.05,.07)):
  for col,nx in enumerate((256,512)):
   ax=axs[row,col]
   ax.plot(xr,pr/(rr*RGAS),color='0.5',lw=2,label='Steady BVP point')
   for order in ('2','3','3f'):
    case=f'n{nx}_x{order}'
    if time==.05:
     p=next((base.ORIGINAL[case]/'output').glob('*.uov_x.00001.athdf'))
    else:
     p=max((SECOND/case/'output').glob('*.uov_x.*.athdf'))
    x,_,_,d,_=base.profile(p)
    jump=(x[np.argmax(abs(np.diff(d['rho'])))]+x[np.argmax(abs(np.diff(d['rho'])))+1])/2
    x=x-jump;mask=(x>=-50)&(x<=100)
    ax.plot(x[mask],d['T_gas'][mask],'-o',color=colors[order],ms=3,
            label=f'xorder={order}')
   ax.set(xlim=(-50,100),xlabel='Shock-aligned $x$ [cm]',
          ylabel=r'$T_{\rm gas}$ [K]',title=f'Nx={nx}, t={time:.3f} s')
   ax.grid(alpha=.2)
 axs[0,0].legend(frameon=False,fontsize=13)
 fig.savefig(OUT/'wor224_mach2_local_profiles_0p05_0p07.pdf',
             metadata={'CreationDate':None})
 fig.savefig(OUT/'wor224_mach2_local_profiles_0p05_0p07.png',dpi=120)
 plt.close(fig)
 (OUT/'manifest.json').write_text(json.dumps({'first_job':361438,
  'second_job':361465,'binary_sha':(SECOND/'binary.sha256').read_text().split()[0],
  'cases':manifest},indent=2)+'\n')
 for row in summary:print(row)


if __name__=='__main__':main()
