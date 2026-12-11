#!/usr/bin/env python3
"""Candidate journal figures: physical damping, convergence, and Alfvén control."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/kosuke/simulation/wor214_narechania_runs_20261211')
ROWS = list(csv.DictReader((HERE/'wave_summary.csv').open()))
NS = (64,128,256,512)
DT = {64:.002,128:.001,256:.0005,512:.00025}
MODES = [('strong','fast'),('strong','slow'),('weak','fast'),('weak','slow')]
MODE_COLORS = {('strong','fast'):'#0072B2',('strong','slow'):'#D55E00',
               ('weak','fast'):'#009E73',('weak','slow'):'#CC79A7'}
N_COLORS = {64:'#D55E00',128:'#E69F00',256:'#56B4E9',512:'#0072B2'}
MARKERS = {64:'o',128:'s',256:'^',512:'D'}

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,
                     'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':7.5,
                     'xtick.labelsize':8,'ytick.labelsize':8,
                     'lines.linewidth':1.7,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,
                     'svg.fonttype':'none','savefig.dpi':300})


def find(case,mode,n):
    matches=[r for r in ROWS if r['case']==case and r['mode']==mode
             and int(r['nx'])==n and abs(float(r['amplitude'])-1e-5)<1e-12
             and abs(float(r['dt_cap'])-DT[n])<1e-10]
    if len(matches)!=1:raise RuntimeError(f'Expected one complete {case} {mode} N={n}; got {len(matches)}')
    return matches[0]


def series(case,mode,n):
    directory=ROOT/f'{case}_{mode}_n{n}_a1e-05_dt{DT[n]:g}'
    setup=json.loads((directory/'setup.json').read_text())
    data=list(csv.DictReader((directory/'fourier_timeseries.csv').open()))
    x=np.array([float(r['time_code']) for r in data])/setup['period_code']
    amplitude=np.array([float(r['mode_amplitude']) for r in data])
    phase=np.unwrap([float(r['mode_phase_rad']) for r in data])
    return x,amplitude/amplitude[0],phase,setup


def save(fig,name):
    for suffix in ('png','pdf','svg'):
        fig.savefig(HERE/f'{name}.{suffix}',bbox_inches='tight')
    plt.close(fig)


fig,axs=plt.subplots(1,3,figsize=(7.15,2.65),layout='constrained')
ax=axs[0]
for n in NS:
    x,a,_,setup=series('strong','fast',n)
    ax.plot(x,a,MARKERS[n],ls='none',color=N_COLORS[n],ms=3.1,
            markevery=max(1,len(x)//10),label=f'N={n}')
x=np.linspace(0,1,200)
eigenvalue=complex(*setup['physical_eigenvalue_s'])
period_s=setup['period_code']*setup['time_unit_s']
ax.plot(x,np.exp(eigenvalue.real*period_s*x),'k-',lw=1.8,label='linear theory')
ax.set(xlabel='time / wave period',ylabel=r'$|\hat\rho_1(t)|/|\hat\rho_1(0)|$',
       title='(a) Radiation-dominated fast')
ax.set_yscale('log');ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(.45,1.45);ax.grid(alpha=.16)
ax.legend(frameon=False,fontsize=7.1,ncol=2,loc='upper right')

for ax,metric,scale,ylabel,title in [
    (axs[1],'gamma_relative_error',100,'damping-rate excess [%]',
     '(b) Physical damping'),
    (axs[2],'phase_speed_relative_error',100,'phase-speed error [%]',
     '(c) Wave propagation')]:
    for case,mode in MODES:
        vals=[find(case,mode,n) for n in NS]
        ax.plot(NS,[scale*float(r[metric]) for r in vals],'-o',ms=3.1,
                color=MODE_COLORS[(case,mode)],label=f'{case} {mode}')
    ax.axhline(0,color='#555555',lw=.75,ls=':')
    ax.set_xscale('log',base=2)
    ax.set_xticks(NS,[str(n) for n in NS])
    ax.set(xlabel='cells per wavelength',ylabel=ylabel,title=title,xlim=(55,580))
    ax.grid(alpha=.16)
axs[1].set_ylim(0,18)
axs[1].legend(frameon=False,fontsize=6.7,ncol=2,loc='upper right')
save(fig,'paper_wave_verification')

fig,axs=plt.subplots(1,2,figsize=(6.95,2.55),layout='constrained')
for n in NS:
    x,a,phase,_=series('weak','alfven',n)
    delta=np.abs(a-1)
    axs[0].plot(x[delta>0],delta[delta>0],'-'+MARKERS[n],
                markevery=max(1,len(x)//9),ms=3.1,color=N_COLORS[n],
                label=f'N={n}')
    axs[1].plot(x,phase+2*np.pi*x,'-'+MARKERS[n],
                markevery=max(1,len(x)//9),ms=3.1,color=N_COLORS[n],
                label=f'N={n}')
axs[0].set_yscale('log')
axs[0].set(xlabel='time / wave period',ylabel=r'$|A(t)/A(0)-1|$',
           title='(a) Numerical amplitude loss')
axs[0].text(.03,.96,'radiative theory: 0',transform=axs[0].transAxes,
            fontsize=7,va='top')
axs[1].set(xlabel='time / wave period',ylabel='phase residual [rad]',
           title='(b) Phase error')
for ax in axs:
    ax.grid(alpha=.16)
axs[0].legend(frameon=False,ncol=2,fontsize=7)
save(fig,'paper_wave_alfven_control')

# This fixed-grid control separates the timestep contribution from the N series.
fig,ax=plt.subplots(figsize=(3.45,2.55),layout='constrained')
for n,dts,color in [(64,(.002,.00075),'#D55E00'),
                    (512,(.00025,.00008),'#0072B2')]:
    vals=[]
    for dt in dts:
        match=[r for r in ROWS if r['case']=='strong' and r['mode']=='fast'
               and int(r['nx'])==n and abs(float(r['amplitude'])-1e-5)<1e-12
               and abs(float(r['dt_cap'])-dt)<1e-10]
        if len(match)!=1:raise RuntimeError(f'Missing fixed-N={n}, dt={dt} control')
        vals.append(match[0])
    mean_dt=[]
    for row in vals:
        directory=ROOT/f'strong_fast_n{n}_a1e-05_dt{float(row["dt_cap"]):g}'
        setup=json.loads((directory/'setup.json').read_text())
        mean_dt.append(setup['period_code']/int(row['cycles']))
    ax.plot(mean_dt,[100*float(r['gamma_relative_error']) for r in vals],
            '-o',ms=4,color=color,label=f'N={n}')
ax.axhline(0,color='#555555',lw=.75,ls=':')
ax.set_xscale('log')
ax.set(xlabel='mean timestep [code time]',ylabel='damping-rate excess [%]',
       title='Radiation-dominated fast: fixed-grid control')
ax.grid(alpha=.16);ax.legend(frameon=False)
save(fig,'paper_wave_timestep_control')
