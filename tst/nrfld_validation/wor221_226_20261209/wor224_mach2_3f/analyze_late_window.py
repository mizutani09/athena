#!/usr/bin/env python3
"""Measure predeclared t=.050/.055/.060 Mach-2 shock stationarity window."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from wor224_analyze_mach2 import profile, reference, average, rel_l1, RGAS

ROOT=Path('/home/kosuke/simulation')
LATE=ROOT/'wor224_mach2_late_20261210/run_job361438'
OUT=HERE/'results_late_window'
REF=ROOT/'athena_wor224_mach2_3f_20261210/tst/nrfld_validation/reference/radiative_shock/mach2_semianalytic_bvp.csv'
ORIGINAL={
 'n256_x2':ROOT/'wor224_mach2_2vs3f_runs_20261210/n256_xorder2',
 'n256_x3':ROOT/'wor224_mach2_3f_runs_20261210/control_n256_retry1',
 'n256_x3f':ROOT/'wor224_mach2_3f_runs_20261210/full_n256',
 'n512_x2':ROOT/'wor224_mach2_2vs3f_runs_20261210/n512_xorder2',
 'n512_x3':ROOT/'wor224_mach2_3f_runs_20261210/control_n512',
 'n512_x3f':ROOT/'wor224_mach2_3f_runs_20261210/full_n512',
}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def metrics(path,ref,case):
 x,l,r,d,t=profile(path)
 # Athena++ writes an intermediate snapshot on the first step crossing dt.
 if not any(abs(t-v)<5e-6 for v in (.05,.055,.06,.065,.07)):
  raise ValueError((path,t))
 if any(not np.all(np.isfinite(v)) or np.min(v)<=0 for v in d.values()):
  raise ValueError('nonpositive field '+str(path))
 jump=(x[np.argmax(abs(np.diff(d['rho'])))]+x[np.argmax(abs(np.diff(d['rho'])))+1])/2
 dx=np.median(r-l)
 x=x-jump;l=l-jump;r=r-jump
 local=(l>=-30)&(r<=80)
 wide=(l>=-800)&(r<=400)
 rc=average(ref,'rho_g_cm3',l[local],r[local])
 pc=average(ref,'p_dyn_cm2',l[local],r[local])
 ec=average(ref,'Er_erg_cm3',l[wide],r[wide])
 m=(x>=-30)&(x<=80)
 return dict(case=case,time_s=t,shock_x_cm=jump,cell_width_cm=dx,
             Tgas_peak_K=float(max(d['T_gas'][m])),
             Tgas_peak_x_aligned_cm=float(x[m][np.argmax(d['T_gas'][m])]),
             Tgas_local_cell_L1=rel_l1(d['T_gas'][local],pc/(rc*RGAS),(r-l)[local]),
             Erad_wide_cell_L1=rel_l1(d['E_rad'][wide],ec,(r-l)[wide]),
             min_rho=float(min(d['rho'])),min_Tgas=float(min(d['T_gas'])),
             min_Erad=float(min(d['E_rad'])),hdf_sha256=sha(path),
             hdf_path=str(path))

def solver(path):
 s=path.read_text()
 statuses=re.findall(r'\[NR\] status=(\S+).*?final_max=([0-9.eE+-]+).*?stage=0',s)
 linear=re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+) target=([0-9.eE+-]+)',s)
 if not statuses or any(a!='converged' for a,b in statuses):
  raise ValueError('Newton failure '+str(path))
 if not linear or any(float(r)>float(target) for _,r,target in linear):
  raise ValueError('linear failure '+str(path))
 return {'steps':len(statuses),'max_nonlinear_residual':max(float(b) for _,b in statuses),
         'fgmres_iterations':sum(int(n) for n,_,_ in linear),
         'max_true_linear_residual':max(float(r) for _,r,_ in linear),
         'backward_retries':s.count('[NR_BACKWARD_RETRY]'),
         'log_sha256':sha(path)}

def main():
 OUT.mkdir(exist_ok=True)
 if not (LATE/'complete.txt').exists():raise ValueError('late job incomplete')
 ref=reference(REF); rows=[]; provenance={}; histories={}; hrows=[]
 for case,old in ORIGINAL.items():
  late=LATE/case
  if not (late/'complete.txt').exists():raise ValueError('late case incomplete '+case)
  hdfs=[next((old/'output').glob('*.uov_x.00001.athdf'))]
  hdfs+=sorted((late/'output').glob('*.uov_x.*.athdf'))
  if len(hdfs)!=3:raise ValueError((case,hdfs))
  solver_old=solver(old/'stdout.log');solver_late=solver(late/'stdout.log')
  for p in hdfs:rows.append(metrics(p,ref,case))
  if not np.allclose([r['time_s'] for r in rows[-3:]],[.05,.055,.06],atol=5e-6):
   raise ValueError('wrong time points '+case)
  hist=np.loadtxt(next((late/'output').glob('*.hst')))
  if hist.ndim!=2 or hist.shape[1]<22 or hist[0,0]<.05 or hist[-1,0]<.06-1e-8:
   raise ValueError('invalid late history '+case)
  histories[case]=hist
  for line in hist:
   hrows.append({'case':case,'time_s':line[0],
    'Tgas_max_K':line[10],'history_shock_x_cm':line[21]})
  provenance[case]={'original_input_sha':sha(old/'input.used'),
   'late_input_sha':sha(late/'input.used'),
   'original_restart_sha':(late/'original_restart.sha256').read_text().split()[0],
   'original_solver':solver_old,'late_solver':solver_late,
   'late_wall_resource':(late/'resources.txt').read_text()}
 with (OUT/'wor224_mach2_late_timeseries.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 with (OUT/'wor224_mach2_late_history.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(hrows[0]),lineterminator='\n');w.writeheader();w.writerows(hrows)
 summary=[]
 for case in ORIGINAL:
  a=[r for r in rows if r['case']==case]
  def relrange(key):
   vals=np.array([r[key] for r in a]);return float(np.ptp(vals)/np.median(vals))
  checks={'Tpeak_range_rel':relrange('Tgas_peak_K'),
          'shock_span_cells':float(np.ptp([r['shock_x_cm'] for r in a])/a[0]['cell_width_cm']),
          'Tgas_L1_range_rel':relrange('Tgas_local_cell_L1'),
          'Erad_L1_range_rel':relrange('Erad_wide_cell_L1')}
  hist=histories[case]
  checks['Tpeak_perstep_range_rel']=float(np.ptp(hist[:,10])/np.median(hist[:,10]))
  checks['history_shock_span_cells']=float(np.ptp(hist[:,21])/a[0]['cell_width_cm'])
  passed=(checks['Tpeak_range_rel']<=.002 and checks['shock_span_cells']<=1 and
          checks['Tgas_L1_range_rel']<=.05 and checks['Erad_L1_range_rel']<=.02)
  summary.append({'case':case,**checks,'stationary_by_declared_rule':passed})
 with (OUT/'wor224_mach2_stationarity.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n');w.writeheader();w.writerows(summary)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,'axes.labelsize':19,
  'xtick.labelsize':16,'ytick.labelsize':16,'lines.linewidth':2,
  'lines.markersize':7,'axes.linewidth':1.2,'pdf.fonttype':42})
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
   for ax,(key,ylabel) in zip(axs.flat,keys):
    ax.plot([r['time_s'] for r in a],[r[key] for r in a],
     color=colors[order],ls='-' if nx==512 else '--',marker='o',
     label=f'N{nx} xorder={order}')
   hist=histories[case]
   axs[0,0].plot(hist[:,0],hist[:,10],color=colors[order],
    ls='-' if nx==512 else '--',lw=.55,alpha=.55)
 for ax,(_,ylabel) in zip(axs.flat,keys):
  ax.set(xlabel='Time [s]',ylabel=ylabel,xticks=(.05,.055,.06))
  ax.grid(alpha=.2)
 axs[0,0].legend(frameon=False,fontsize=12,ncol=2)
 axs[2,1].axis('off')
 fig.savefig(OUT/'wor224_mach2_late_window.pdf',metadata={'CreationDate':None})
 fig.savefig(OUT/'wor224_mach2_late_window.png',dpi=120)
 plt.close(fig)
 (OUT/'manifest.json').write_text(json.dumps({'source_commit':'9122b534636eeeaacf5315cda2abb40b5777bd46',
  'source_tree':'e422a2b834c3f7b4c62900a2f9540a0d41bf6350',
  'late_binary_sha':(LATE/'binary.sha256').read_text().split()[0],
  'reference_sha':sha(REF),'cases':provenance},indent=2)+'\n')
 for row in summary:print(row)

if __name__=='__main__':main()
