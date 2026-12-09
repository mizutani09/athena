#!/usr/bin/env python3
"""Compare face-aligned Mach-2 PLM/PPM runs with point and cell-average BVP data."""
import argparse
import csv
import hashlib
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

RGAS=83145100.0


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def records(log,marker):
    return [dict(re.findall(r'(\w+)=([^\s]+)',line)) for line in log.splitlines()
            if line.startswith(marker)]


def reference(path):
    a=np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8')
    fields={}
    for name in ('rho_g_cm3','p_dyn_cm2','Er_erg_cm3'):
        fields[name]=[]
        for branch in ('upstream','downstream'):
            mask=a['branch']==branch
            x=np.asarray(a['x_cm'][mask],float)
            y=np.asarray(a[name][mask],float)
            if branch=='upstream':
                x=np.r_[x,0.];y=np.r_[y,y[-1]]
            else:
                x=np.r_[0.,x];y=np.r_[y[0],y]
            fields[name].append(PchipInterpolator(x,y,extrapolate=False))
    return fields


def point(ref,name,x):
    out=np.empty_like(x)
    mask=x<0
    out[mask]=ref[name][0](x[mask]);out[~mask]=ref[name][1](x[~mask])
    return out


def average(ref,name,left,right):
    value=np.empty_like(left)
    for i,(a,b) in enumerate(zip(left,right)):
        if a<0 and b>0:
            value[i]=(ref[name][0].integrate(a,0)+ref[name][1].integrate(0,b))/(b-a)
        else:
            value[i]=ref[name][0 if b<=0 else 1].integrate(a,b)/(b-a)
    return value


def profile(path):
    with h5py.File(path) as h:
        if h['user_out_var'].dtype!=np.dtype('float64'):
            raise ValueError('double HDF required')
        names=[v.decode() if isinstance(v,bytes) else str(v)
               for v in h.attrs['VariableNames']]
        u=h['user_out_var'][:]
        xleft=h['x1f'][:,:-1].reshape(-1)
        xright=h['x1f'][:,1:].reshape(-1)
        x=(xleft+xright)/2
        order=np.argsort(x)
        data={name:u[names.index(name),:,0,0,:].reshape(-1)[order]
              for name in ('rho','P_gas','T_gas','E_rad','T_rad')}
        return x[order],xleft[order],xright[order],data,float(h.attrs['Time'])


def rel_l1(num,ref,weight):
    return float(np.sum(abs(num-ref)*weight)/np.sum(abs(ref)*weight))


def history_stationarity(path):
    """Scalar late-time diagnostics; these do not prove full-profile stationarity."""
    hist=np.loadtxt(path)
    if hist.ndim!=2 or hist.shape[1]<25 or hist[0,0]!=0:
        raise RuntimeError(f'invalid Mach 2 history: {path}')
    at_04=hist[np.argmin(abs(hist[:,0]-.04))]
    last=hist[-1]
    if abs(at_04[0]-.04)>1e-5 or abs(last[0]-.05)>1e-10:
        raise RuntimeError(f'incomplete Mach 2 history: {path}')
    window=hist[(hist[:,0]>=.045)&(hist[:,0]<.05)]
    if len(window)<10:raise RuntimeError(f'late history too short: {path}')
    return dict(Tgas_max_at_0p04_K=float(at_04[10]),
                Tgas_max_at_0p05_K=float(last[10]),
                Tgas_max_relative_change_0p04_to_0p05=float(last[10]/at_04[10]-1),
                xshock_span_0p045_to_0p05_cm=float(np.ptp(window[:,21])),
                rel_Tgas_p99_0p045_to_0p05_excluding_final=float(
                    np.percentile(window[:,19],99)),
                rel_Tgas_final_history_row=float(last[19]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('reference',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ref=reference(a.reference)
    labels=('n256_plm','n256_ppm','n512_plm','n512_ppm')
    rows=[];profiles={}
    for label in labels:
        case=a.run/label
        if not (case/'complete.txt').exists():raise RuntimeError(f'incomplete {label}')
        path=next((case/'output').glob('*.uov_x.00001.athdf'))
        x,left,right,data,time=profile(path)
        if abs(time-.05)>1e-12:raise RuntimeError(f'wrong time {label}: {time}')
        if any(not np.all(np.isfinite(v)) or np.min(v)<=0 for v in data.values()):
            raise RuntimeError(f'bad physical field {label}')
        jump=(x[np.argmax(abs(np.diff(data['rho'])))]+x[np.argmax(abs(np.diff(data['rho'])))+1])/2
        shift=-jump
        x=x+shift;left=left+shift;right=right+shift
        mask=(left>=-800)&(right<=400)
        width=right-left
        rpoint=point(ref,'rho_g_cm3',x[mask])
        ppoint=point(ref,'p_dyn_cm2',x[mask])
        epoint=point(ref,'Er_erg_cm3',x[mask])
        rcell=average(ref,'rho_g_cm3',left[mask],right[mask])
        pcell=average(ref,'p_dyn_cm2',left[mask],right[mask])
        ecell=average(ref,'Er_erg_cm3',left[mask],right[mask])
        tpoint=ppoint/(rpoint*RGAS)
        tcell=pcell/(rcell*RGAS)
        log=(case/'stdout.log').read_text()
        nr=[r for r in records(log,'[NR] status=') if r.get('stage')=='0']
        linear=records(log,'[LINEAR_FGMRES]')
        if not nr or any(r['status']!='converged' or float(r['final_max'])>1e-10 for r in nr):
            raise RuntimeError(f'Newton failed {label}')
        if not linear or any(float(r['relative_residual'])>float(r['target']) for r in linear):
            raise RuntimeError(f'linear failed {label}')
        mtemp=(x>=-30)&(x<=80)
        local=(left>=-30)&(right<=80)
        local_tpoint=point(ref,'p_dyn_cm2',x[local])/(point(ref,'rho_g_cm3',x[local])*RGAS)
        local_tcell=(average(ref,'p_dyn_cm2',left[local],right[local])
                     /(average(ref,'rho_g_cm3',left[local],right[local])*RGAS))
        peak=np.argmax(data['T_gas'][mtemp])
        peak_x=x[mtemp][peak];peak_T=data['T_gas'][mtemp][peak]
        downstream=207.757
        area=float(np.sum(np.maximum(data['T_gas'][mtemp]-downstream,0)*width[mtemp]))
        row=dict(case=label,nx=len(x),time=time,shock_jump_before_shift=jump,
                 applied_shift=shift,peak_Tgas_K=peak_T,peak_x_after_shift_cm=peak_x,
                 integrated_positive_T_excess_K_cm=area,
                 density_cell_average_l1=rel_l1(data['rho'][mask],rcell,width[mask]),
                 density_point_l1=rel_l1(data['rho'][mask],rpoint,width[mask]),
                 Tgas_cell_average_l1=rel_l1(data['T_gas'][mask],tcell,width[mask]),
                 Tgas_point_l1=rel_l1(data['T_gas'][mask],tpoint,width[mask]),
                 Tgas_local_cell_average_l1=rel_l1(data['T_gas'][local],
                                                   local_tcell,width[local]),
                 Tgas_local_point_l1=rel_l1(data['T_gas'][local],local_tpoint,width[local]),
                 Erad_cell_average_l1=rel_l1(data['E_rad'][mask],ecell,width[mask]),
                 Erad_point_l1=rel_l1(data['E_rad'][mask],epoint,width[mask]),
                 min_rho=float(np.min(data['rho'])),min_Tgas=float(np.min(data['T_gas'])),
                 min_Erad=float(np.min(data['E_rad'])),steps=len(nr),
                 max_newton_iterations=max(int(r['iterations']) for r in nr),
                 max_newton_final_max=max(float(r['final_max']) for r in nr),
                 fgmres_iterations=sum(int(r['iterations']) for r in linear),
                 max_true_linear_residual=max(float(r['relative_residual']) for r in linear),
                 hdf_sha256=sha(path),input_sha256=sha(case/'input.used'))
        row.update(history_stationarity(next((case/'output').glob('*.hst'))))
        rows.append(row)
        profiles[label]=(x,data)
        with (a.out/f'wor224_{label}_profile.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['x_aligned','rho','Tgas','Erad','rho_reference_point',
                                         'Tgas_reference_point','Erad_reference_point'])
            rp=point(ref,'rho_g_cm3',x);pp=point(ref,'p_dyn_cm2',x)
            ep=point(ref,'Er_erg_cm3',x)
            for i in range(len(x)):
                w.writerow([x[i],data['rho'][i],data['T_gas'][i],data['E_rad'][i],
                            rp[i],pp[i]/(rp[i]*RGAS),ep[i]])
    with (a.out/'wor224_mach2_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.family':'serif','font.size':20,
                         'axes.labelsize':25,'xtick.labelsize':20,
                         'ytick.labelsize':20,'axes.linewidth':1.2,
                         'lines.linewidth':2,'lines.markersize':4})
    fig,ax=plt.subplots(1,2,figsize=(16,6),constrained_layout=True)
    xx=np.linspace(-50,100,1500)
    rp=point(ref,'rho_g_cm3',xx);pp=point(ref,'p_dyn_cm2',xx)
    ax[0].plot(xx,pp/(rp*RGAS),color='0.3',label='BVP point reference')
    ax[1].plot(xx,rp,color='0.3',label='BVP point reference')
    for label in labels:
        x,data=profiles[label]
        sel=(x>=-50)&(x<=100)
        ax[0].plot(x[sel],data['T_gas'][sel],'-o',ms=3,label=label)
        ax[1].plot(x[sel],data['rho'][sel],'-o',ms=3,label=label)
    ax[0].set(xlabel='Aligned x [cm]',ylabel='$T_{\\rm gas}$ [K]')
    ax[1].set(xlabel='Aligned x [cm]',ylabel='$\\rho$ [g cm$^{-3}$]')
    ax[0].legend(frameon=False,fontsize=16)
    fig.savefig(a.out/'wor224_mach2_plm_ppm.pdf')
    fig.savefig(a.out/'wor224_mach2_plm_ppm.png',dpi=180)
    for row in rows:print(row)


if __name__=='__main__':main()
