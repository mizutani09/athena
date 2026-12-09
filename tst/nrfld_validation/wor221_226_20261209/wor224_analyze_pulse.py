#!/usr/bin/env python3
"""Analyze matched pulse PLM/PPM frames at one physical end time."""
import argparse
import csv
import hashlib
import math
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

T0=1e7
RHO0=1.2
A_RAD=7.5657e-15
GAMMA=5/3
TIME_UNIT=1/math.sqrt(4.28129270484549e14/1.2)
FIELDS=('rho','vel1','vel2','vel3','Tgas','Erad','Pgas')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def records(log,marker):
    return [dict(re.findall(r'(\w+)=([^\s]+)',line)) for line in log.splitlines()
            if line.startswith(marker)]


def read(path):
    with h5py.File(path) as h:
        if h['user_out_var'].dtype!=np.dtype('float64'):
            raise RuntimeError('double HDF required')
        names=[x.decode() if isinstance(x,bytes) else str(x)
               for x in h.attrs['VariableNames']]
        fields={key:np.asarray(h['user_out_var'][names.index(key)],float) for key in FIELDS}
        x=np.asarray(h['x1v'],float)
        loc=np.asarray(h['LogicalLocations'],int)
        nx=int(h.attrs['RootGridSize'][0]);bs=int(h.attrs['MeshBlockSize'][0])
        full={key:np.empty((8,8,nx)) for key in FIELDS}
        xx=np.empty(nx)
        for b,l in enumerate(loc):
            sl=slice(l[0]*bs,(l[0]+1)*bs)
            xx[sl]=x[b]
            for key in FIELDS:full[key][:,:,sl]=fields[key][b]
        return xx,full,float(h.attrs['Time']),int(h.attrs['NumCycles'])


def health(log):
    attempts=[r for r in records(log,'[NR] status=') if r.get('stage')=='0']
    n=[r for r in attempts if r.get('status') in ('converged','accepted_backward_retry')]
    failed=[r for r in attempts if r.get('status') not in ('converged','accepted_backward_retry')]
    retry_events=records(log,'[NR_BACKWARD_RETRY]')
    l=records(log,'[LINEAR_FGMRES]')
    if not n or [int(r['cycle']) for r in n]!=list(range(len(n))) \
            or any(float(r['final_max'])>1e-8 for r in n):
        raise RuntimeError('nonconverged Newton')
    if len(failed)!=len(retry_events) or any(r.get('status')!='stagnation' for r in failed) \
            or any(r.get('status')!='accepted_backward_retry' for r in n
                   if any(int(f['cycle'])==int(r['cycle']) for f in failed)):
        raise RuntimeError('unpaired Newton failure/retry')
    if not l or any(float(r['relative_residual'])>float(r['target']) for r in l):
        raise RuntimeError('nonconverged FGMRES')
    return dict(steps=len(n),max_newton_iterations=max(int(r['iterations']) for r in n),
                attempted_newton_iterations=sum(int(r['iterations']) for r in attempts),
                primary_stagnation_count=len(failed),backward_retry_count=len(retry_events),
                fgmres_iterations=sum(int(r['iterations']) for r in l),
                max_newton_final_max=max(float(r['final_max']) for r in n),
                max_true_linear_residual=max(float(r['relative_residual']) for r in l))


def integrals(full,dx):
    r=full['rho'];p=full['Pgas'];e=full['Erad']
    kinetic=.5*r*sum(full[f'vel{i}']**2 for i in (1,2,3))
    vol=dx**3
    return float(r.sum()*vol),float((p/(GAMMA-1)+e+kinetic).sum()*vol)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    states={};rows=[]
    for frame in ('static','moving'):
        for order in ('plm','ppm'):
            label=f'{frame}_{order}';case=a.run/label
            if not (case/'complete.txt').exists():raise RuntimeError(f'incomplete {label}')
            files=sorted((case/'output').glob('*.uov_x_final.*.athdf'))
            if len(files)<2:raise RuntimeError(f'missing HDF {label}')
            x0,u0,t0,c0=read(files[0]);x,u,t,c=read(files[-1])
            if t0!=0 or c0!=0 or not math.isclose(t,906.75278,rel_tol=1e-12):
                raise RuntimeError(f'wrong time {label}: {t}')
            if not np.array_equal(x,x0):raise RuntimeError('grid changed')
            if any(not np.all(np.isfinite(v)) for v in u.values()):
                raise RuntimeError(f'nonfinite field {label}')
            if any(np.min(u[key])<=0 for key in ('rho','Tgas','Erad','Pgas')):
                raise RuntimeError(f'nonpositive thermodynamics {label}')
            log=(case/'stdout.log').read_text()
            h=health(log)
            if h['steps']!=c:raise RuntimeError(f'cycle/accepted-step mismatch {label}')
            dx=1024/len(x)
            mass0,energy0=integrals(u0,dx)
            mass,energy=integrals(u,dx)
            row=dict(case=label,nx=len(x),cycles=c,physical_time_code=t,
                     mass_relative_drift=(mass-mass0)/mass0,
                     total_energy_relative_drift=(energy-energy0)/energy0,
                     x_profile_sha256=sha(files[-1]),input_sha256=sha(case/'input.used'),
                     **h)
            rows.append(row)
            state={key:v.mean(axis=(0,1)) for key,v in u.items()}
            spread={key:float(np.max(v.max(axis=(0,1))-v.min(axis=(0,1))))
                    for key,v in u.items()}
            states[label]=(x,state,spread)
    for order in ('plm','ppm'):
        x,s,spread_s=states[f'static_{order}']
        xm,m,spread_m=states[f'moving_{order}']
        if not np.array_equal(x,xm):raise RuntimeError('frame grids differ')
        shift=1e6*906.75278*TIME_UNIT
        with (a.out/f'wor224_pulse_{order}_profiles.csv').open('w',newline='') as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(['x_cm','shift_cm']+[f'{key}_{tag}' for key in ('rho','Tgas','Erad','vel1')
                                                 for tag in ('static','moving_aligned','difference')])
            aligned={}
            for key in ('rho','Tgas','Erad','vel1'):
                aligned[key]=np.interp(x+shift,np.r_[x-1024,x,x+1024],np.tile(m[key],3))
                if key=='vel1':aligned[key]-=1e6
            for i,xi in enumerate(x):
                w.writerow([xi,shift]+[v for key in ('rho','Tgas','Erad','vel1')
                         for v in (s[key][i],aligned[key][i],aligned[key][i]-s[key][i])])
        for row in rows:
            if row['case']!=f'static_{order}':continue
            row['imposed_shift_cm']=shift
            row['max_transverse_rho_spread']=spread_s['rho']
            row['max_transverse_Tgas_spread']=spread_s['Tgas']
            for key,base in [('rho',RHO0),('Tgas',T0),('Erad',A_RAD*T0**4)]:
                row[f'{key}_frame_pulse_contrast_l1']=float(
                    np.sum(abs(aligned[key]-s[key]))/np.sum(abs(s[key]-base)))
            row['velocity_frame_max_abs_cm_s']=float(np.max(abs(aligned['vel1']-s['vel1'])))
        for row in rows:
            if row['case']==f'moving_{order}':
                row['imposed_shift_cm']=shift
                row['max_transverse_rho_spread']=spread_m['rho']
                row['max_transverse_Tgas_spread']=spread_m['Tgas']
    for frame in ('static','moving'):
        x,plm,_=states[f'{frame}_plm'];xp,ppm,_=states[f'{frame}_ppm']
        if not np.array_equal(x,xp):raise RuntimeError('order grids differ')
        for row in rows:
            if row['case']!=f'{frame}_ppm':continue
            for key,base in [('rho',RHO0),('Tgas',T0),('Erad',A_RAD*T0**4)]:
                row[f'{key}_ppm_minus_plm_pulse_contrast_l1']=float(
                    np.sum(abs(ppm[key]-plm[key]))/np.sum(abs(plm[key]-base)))
    cols=[]
    for row in rows:
        for key in row:
            if key not in cols:cols.append(key)
    with (a.out/'wor224_pulse_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,lineterminator="\n");w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.family':'serif','font.size':20,
                         'axes.labelsize':25,'xtick.labelsize':20,
                         'ytick.labelsize':20,'axes.linewidth':1.2,
                         'lines.linewidth':2,'lines.markersize':4})
    fig,ax=plt.subplots(2,2,figsize=(16,10),constrained_layout=True,
                       sharex='col',height_ratios=(2,1))
    for order,color in [('plm','tab:blue'),('ppm','tab:orange')]:
        x,s,_=states[f'static_{order}'];xm,m,_=states[f'moving_{order}']
        shift=1e6*906.75278*TIME_UNIT
        for j,(key,background) in enumerate((('Tgas',T0),('Erad',A_RAD*T0**4))):
            aligned=np.interp(x+shift,np.r_[x-1024,x,x+1024],np.tile(m[key],3))
            amplitude=np.max(abs(s[key]-background))
            ax[0,j].plot(x,s[key],'-',color=color,label=f'{order.upper()} static')
            ax[0,j].plot(x,aligned,'--',color=color,label=f'{order.upper()} moving aligned')
            ax[1,j].plot(x,(aligned-s[key])/amplitude,'-',color=color,
                         label=f'{order.upper()}')
    ax[0,0].set(ylabel='$T_{\\rm gas}$ [K]',xlim=(-120,120))
    ax[0,1].set(ylabel='$E_{\\rm rad}$ [erg cm$^{-3}$]',xlim=(-120,120))
    ax[1,0].set(xlabel='$x$ [cm]',ylabel=r'$(T_m-T_s)/A_T$',xlim=(-120,120))
    ax[1,1].set(xlabel='$x$ [cm]',ylabel=r'$(E_{r,m}-E_{r,s})/A_E$',xlim=(-120,120))
    for axis in ax[1]:axis.axhline(0,color='0.6',linewidth=1)
    ax[0,0].legend(frameon=False,fontsize=15)
    ax[1,0].legend(frameon=False,fontsize=15)
    fig.savefig(a.out/'wor224_pulse_plm_ppm.pdf')
    fig.savefig(a.out/'wor224_pulse_plm_ppm.png',dpi=180)
    for row in rows:print(row)


if __name__=='__main__':main()
