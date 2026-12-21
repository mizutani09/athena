#!/usr/bin/env python3
"""Figures for the periodic oblique 3D RMHD eigenmode test."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
MODES=(('strong','fast'),('strong','slow'),('weak','fast'),('weak','slow'))
COLORS={('strong','fast'):'#0072B2',('strong','slow'):'#D55E00',
        ('weak','fast'):'#009E73',('weak','slow'):'#CC79A7'}
NS=(48,96,192,384,768,1536)
NCOLORS={48:'#D55E00',96:'#E69F00',192:'#56B4E9',384:'#0072B2',
         768:'#009E73',1536:'#CC79A7'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,
                     'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':7.4,
                     'xtick.labelsize':8,'ytick.labelsize':8,
                     'lines.linewidth':1.7,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,
                     'svg.fonttype':'none','savefig.dpi':300})

def save(fig,out,name):
    out.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png','svg'):
        path=out/f'{name}.{ext}'
        fig.savefig(path,bbox_inches='tight')
        if ext=='svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)

def rows(path):
    return list(csv.DictReader(path.open()))

def get(root,case,mode,n,cfl=.2):
    stem=f'rect_{case}_{mode}_n{n}_cfl{cfl:g}'
    for suffix in ('','_mb32','_mb64'):
        d=root/(stem+suffix)
        if (d/'fourier_timeseries.csv').exists():return d
    return None

def profile(d,tag):
    return rows(d/f'profile_{tag}.csv')

def field_profile(data,name,ea=None):
    if name=='uA':return np.array([sum(float(r[f'vel{i+1}'])*ea[i] for i in range(3)) for r in data])
    if name=='BA':return np.array([sum(float(r[f'Bcc{i+1}'])*ea[i] for i in range(3)) for r in data])
    return np.array([float(r[name]) for r in data])

def plot_geometry(out):
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    ek=np.array((1,2,3))/np.sqrt(14)
    et=np.array((1,1,-1))/np.sqrt(3)
    ea=np.cross(ek,et)
    B=(ek+et)/np.sqrt(2)
    fig=plt.figure(figsize=(5.4,4.0),layout='constrained')
    ax=fig.add_subplot(111,projection='3d')
    for vec,col,label in ((ek,'#0072B2',r'$\hat{\bf k}$'),(B,'#D55E00',r'$\hat{\bf B}_0$'),
                          (et,'#009E73',r'$\hat{\bf e}_t$'),(ea,'#CC79A7',r'$\hat{\bf e}_A$')):
        ax.quiver(0,0,0,*vec,color=col,linewidth=2.2,arrow_length_ratio=.12,label=label)
    ax.set(xlim=(-.9,1.0),ylim=(-.9,1.0),zlim=(-.9,1.0),xlabel='$x_1$',ylabel='$x_2$',zlabel='$x_3$')
    ax.set_box_aspect((1,1,1));ax.view_init(elev=24,azim=-61)
    ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(0.0,.98))
    save(fig,out,'figure_1_geometry')

def plot_profiles(root,out):
    available=[n for n in NS if all(get(root,c,m,n) and
                    (get(root,c,m,n)/'profile_final.csv').exists() for c,m in MODES)]
    if not available:return None
    n=max(available)
    fig,axs=plt.subplots(4,2,figsize=(7.15,7.4),layout='constrained',sharex=True)
    for ri,(case,mode) in enumerate(MODES):
        d=get(root,case,mode,n);setup=json.loads((d/'setup.json').read_text())
        ini=profile(d,'initial');fin=profile(d,'final')
        phase=np.array([float(r['phase']) for r in fin])
        tref=float(fin[0]['time']);s=complex(*setup['s_physical'])*setup['time_unit_s']
        full=np.prod(np.sinc(np.array((1/n,2/n,3/n))))
        for ci,(key,var,sym) in enumerate((('rho','rho',r'$\delta\rho$'),('er','Er',r'$\delta E_r$'))):
            ax=axs[ri,ci];yi=field_profile(ini,var);yf=field_profile(fin,var)
            background=yi.mean();scale=max(abs(yi-background))
            eigen=complex(*setup['coefficients'][key])
            ref=setup['amplitude']*full*np.real(eigen*np.exp(s*tref+2j*np.pi*phase))
            ax.plot(phase,(yi-background)/scale,color='#80858A',ls=':',lw=1.3,label='initial')
            ax.plot(phase,ref/scale,color='black',ls='--',lw=1.45,label='linear theory')
            ax.plot(phase,(yf-background)/scale,color=COLORS[(case,mode)],lw=1.6,label='Athena++')
            ax.axhline(0,color='#bbbbbb',lw=.55)
            ax.set(ylabel=sym+'/ initial peak',title=f'({chr(97+ri*2+ci)}) {case} {mode}: {var}')
            ax.grid(alpha=.15)
    axs[0,0].legend(frameon=False,ncol=3,fontsize=6.8)
    for ax in axs[-1]:ax.set_xlabel('phase $\\boldsymbol{k}\\cdot\\boldsymbol{x}/2\\pi$ mod 1')
    fig.suptitle(f'Oblique 3D eigenmode profiles, $N_1={n}$, final time = one wave period',fontsize=10)
    save(fig,out,'figure_2_profiles')
    d=get(root,'strong','alfven',n)
    if d and (d/'profile_final.csv').exists():
        setup=json.loads((d/'setup.json').read_text());ea=np.array(setup['basis']['ea'])
        ini=profile(d,'initial');fin=profile(d,'final');phase=np.array([float(r['phase']) for r in fin])
        s=complex(*setup['s_physical'])*setup['time_unit_s'];tref=float(fin[0]['time'])
        full=np.prod(np.sinc(np.array((1/n,2/n,3/n))))
        coeff=setup['coefficients']
        u=np.dot(np.array([complex(*coeff[f'u{i+1}']) for i in range(3)]),ea)
        b=np.dot(np.array([complex(*coeff[f'db{i+1}']) for i in range(3)]),ea)
        fig,axs=plt.subplots(1,2,figsize=(7.15,2.7),layout='constrained')
        for ax,var,c,sym in zip(axs,('uA','BA'),(u,b),(r'$\delta u_A$',r'$\delta B_A$')):
            yi=field_profile(ini,var,ea);yf=field_profile(fin,var,ea)
            background=yi.mean();scale=max(abs(yi-background))
            ref=setup['amplitude']*full*np.real(c*np.exp(s*tref+2j*np.pi*phase))
            ax.plot(phase,(yi-background)/scale,':',color='#80858A',label='initial')
            ax.plot(phase,ref/scale,'--',color='black',label='linear theory')
            ax.plot(phase,(yf-background)/scale,color='#0072B2',label='Athena++')
            ax.set(xlabel='wave phase',ylabel=sym+'/ initial peak');ax.grid(alpha=.15)
        axs[0].legend(frameon=False,fontsize=7)
        save(fig,out,'figure_3_alfven_profile')
    return n

def plot_times(root,out):
    fig,axs=plt.subplots(4,2,figsize=(7.15,7.5),layout='constrained',sharex=True)
    for ri,(case,mode) in enumerate(MODES):
        axa,axp=axs[ri]
        anyrun=False
        for n in NS:
            d=get(root,case,mode,n)
            if not d or not (d/'fourier_timeseries.csv').exists():continue
            data=rows(d/'fourier_timeseries.csv');setup=json.loads((d/'setup.json').read_text())
            x=np.array([float(r['time']) for r in data])/setup['period_code']
            amp=np.array([float(r['amplitude_ratio']) for r in data])
            err=np.array([float(r['phase_relative_rad']) for r in data])
            axa.plot(x,amp,color=NCOLORS[n],marker='o',ms=2.2,markevery=max(1,len(x)//12),label=f'$N_1={n}$')
            axp.plot(x,abs(err)/(2*np.pi),color=NCOLORS[n],marker='o',ms=2.2,markevery=max(1,len(x)//12))
            anyrun=True
        if not anyrun:continue
        d=get(root,case,mode,min(n for n in NS if get(root,case,mode,n)))
        setup=json.loads((d/'setup.json').read_text());s=complex(*setup['s_physical'])*setup['time_unit_s']
        x=np.linspace(0,1,200)
        axa.plot(x,np.exp(s.real*setup['period_code']*x),'k--',lw=1.25,label='linear theory')
        axa.set_yscale('log');axp.set_yscale('log')
        axa.set(ylabel=r'$|\hat q(t)/\hat q(0)|$',title=f'({chr(97+2*ri)}) {case} {mode}: Fourier amplitude')
        axp.set(ylabel=r'$|\Delta\phi|/2\pi$',title=f'({chr(98+2*ri)}) {case} {mode}: phase error')
        axa.grid(alpha=.15,which='both');axp.grid(alpha=.15,which='both')
    axs[0,0].legend(frameon=False,fontsize=6.8,ncol=2)
    for ax in axs[-1]:ax.set_xlabel('time / linear wave period')
    save(fig,out,'figure_4_fourier_time')

def valid(r):
    stem=f"rect_{r['case']}_{r['mode']}_n{r['n']}_cfl{float(r['cfl']):g}"
    return r['run']==stem or (int(r['n'])>384 and r['run'] in (stem+'_mb32',stem+'_mb64'))

def plot_convergence(root,out,summary):
    data=[r for r in summary if valid(r) and abs(float(r['cfl'])-.2)<1e-6]
    if not data:return
    fig,axs=plt.subplots(1,2,figsize=(7.15,2.7),layout='constrained')
    for case,mode in MODES:
        vals=sorted((r for r in data if r['case']==case and r['mode']==mode),key=lambda x:int(x['n']))
        if not vals:continue
        nn=np.array([int(r['n']) for r in vals]);col=COLORS[(case,mode)]
        axs[0].plot(nn,[abs(float(r['gamma_rel_error'])) for r in vals],'-o',ms=3,color=col,label=f'{case} {mode}')
        axs[1].plot(nn,[abs(float(r['omega_rel_error'])) for r in vals],'-o',ms=3,color=col,label=f'{case} {mode}')
    guide=np.array([n for n in NS if any(int(r['n'])==n for r in data)])
    axs[0].plot(guide,.5*(guide/48)**-1,'--',lw=1,color='#777777',label='$N_1^{-1}$ guide')
    axs[0].plot(guide,.5*(guide/48)**-2,':',lw=1.3,color='#777777',label='$N_1^{-2}$ guide')
    axs[1].plot(guide,.005*(guide/48)**-1,'--',lw=1,color='#777777')
    axs[1].plot(guide,.005*(guide/48)**-2,':',lw=1.3,color='#777777')
    for ax in axs:
        ax.set_xscale('log',base=2);ax.set_yscale('log')
        ax.set_xticks(guide,[str(x) for x in guide]);ax.set_xlabel('$N_1$ (effective $N_\\lambda=N_1/\\sqrt{14}$)')
        ax.grid(alpha=.15,which='both')
    axs[0].set(ylabel=r'$|\Gamma_{\rm num}/\Gamma_{\rm lin}-1|$',title='(a) Physical damping rate')
    axs[1].set(ylabel=r'$|\omega_{\rm num}/\omega_{\rm lin}-1|$',title='(b) Phase frequency')
    axs[0].legend(frameon=False,fontsize=6.5,ncol=2)
    save(fig,out,'figure_5_convergence')

def plot_alfven(root,out,summary):
    vals=sorted((r for r in summary if valid(r) and r['mode']=='alfven' and
                 abs(float(r['cfl'])-.2)<1e-6),key=lambda x:int(x['n']))
    if not vals:return
    nn=np.array([int(r['n']) for r in vals]);amp=np.array([abs(float(r['amplitude_final_ratio'])-1) for r in vals]);
    phi=np.array([abs(float(r['phase_final_error_rad']))/(2*np.pi) for r in vals])
    fig,axs=plt.subplots(1,2,figsize=(7.15,2.55),layout='constrained')
    for ax,yy,title,ylabel,p in ((axs[0],amp,'(a) Amplitude after one period',r'$|A(T)/A(0)-1|$',3),
                                (axs[1],phi,'(b) Phase after one period',r'$|\Delta\phi(T)|/2\pi$',2)):
        ax.plot(nn,yy,'o-',ms=3.4,color='#0072B2',label='Athena++')
        ax.plot(nn,yy[-1]*(nn/nn[-1])**-p,'--',lw=1,color='#777777',label=f'$N_1^{{-{p}}}$ guide')
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(nn,[str(x) for x in nn])
        ax.set(xlabel='$N_1$',ylabel=ylabel,title=title);ax.grid(alpha=.15,which='both')
    axs[0].legend(frameon=False,fontsize=7)
    axs[1].legend(frameon=False,fontsize=7)
    save(fig,out,'figure_6_alfven_control')

def plot_paper_candidate(out,summary):
    """The two observables that most directly test FLD damping and 3D MHD."""
    data=[r for r in summary if valid(r) and abs(float(r['cfl'])-.2)<1e-6]
    fig,axs=plt.subplots(1,2,figsize=(7.15,2.7),layout='constrained')
    for case,mode in MODES:
        vals=sorted((r for r in data if r['case']==case and r['mode']==mode),
                    key=lambda x:int(x['n']))
        if not vals:continue
        nn=np.array([int(r['n']) for r in vals])
        yy=np.array([abs(float(r['gamma_rel_error'])) for r in vals])
        axs[0].plot(nn,yy,'-o',ms=3,color=COLORS[(case,mode)],label=f'{case} {mode}')
    alf=sorted((r for r in data if r['mode']=='alfven'),key=lambda x:int(x['n']))
    if alf:
        nn=np.array([int(r['n']) for r in alf])
        yy=np.array([abs(float(r['phase_final_error_rad']))/(2*np.pi) for r in alf])
        axs[1].plot(nn,yy,'-o',ms=3,color='#0072B2',label='Athena++')
        axs[1].plot(nn,yy[-1]*(nn/nn[-1])**-2,'--',lw=1,color='#777777',
                    label='$N_1^{-2}$ guide')
    guide=np.array([n for n in NS if any(int(r['n'])==n for r in data)])
    axs[0].plot(guide,.5*(guide/48)**-1,'--',lw=1,color='#777777',
                label='$N_1^{-1}$ guide')
    for ax in axs:
        ax.set_xscale('log',base=2);ax.set_yscale('log')
        ax.set_xticks(guide,[str(n) for n in guide]);ax.set_xlabel('$N_1$')
        ax.grid(alpha=.15,which='both')
    axs[0].set(ylabel=r'$|\Gamma_{\rm num}/\Gamma_{\rm lin}-1|$',
               title='(a) Radiative magnetosonic damping')
    axs[1].set(ylabel=r'$|\Delta\phi_{\rm A}(T)|/2\pi$',
               title=r'(b) Alfvén phase, $\Gamma_{\rm A}=0$')
    axs[0].legend(frameon=False,fontsize=6.5,ncol=2)
    axs[1].legend(frameon=False,fontsize=6.7)
    save(fig,out,'paper_candidate_3d_convergence')

def plot_alfven_time(root,out):
    fig,axs=plt.subplots(1,2,figsize=(7.15,2.6),layout='constrained')
    anyrun=False
    for n in (48,96,192,384):
        d=get(root,'strong','alfven',n)
        if not d:continue
        setup=json.loads((d/'setup.json').read_text())
        data=rows(d/'fourier_timeseries.csv')
        x=np.array([float(r['time']) for r in data])/setup['period_code']
        amp=np.array([float(r['amplitude_ratio']) for r in data])
        err=np.array([float(r['phase_relative_rad']) for r in data])
        axs[0].plot(x[1:],abs(amp[1:]-1),'-o',ms=2.2,markevery=max(1,len(x)//12),
                    color=NCOLORS[n],label=f'$N_1={n}$')
        axs[1].plot(x[1:],abs(err[1:])/(2*np.pi),'-o',ms=2.2,markevery=max(1,len(x)//12),
                    color=NCOLORS[n])
        anyrun=True
    if not anyrun:plt.close(fig);return
    for ax in axs:ax.set_yscale('log');ax.set_xlabel('time / Alfvén period');ax.grid(alpha=.15,which='both')
    axs[0].set(ylabel=r'$|A(t)/A(0)-1|$',title='(a) Alfvén amplitude deviation')
    axs[1].set(ylabel=r'$|\Delta\phi(t)|/2\pi$',title='(b) Alfvén phase error')
    axs[0].legend(frameon=False,fontsize=7)
    save(fig,out,'figure_6b_alfven_time')

def plot_orders(root,out,summary):
    data=[r for r in summary if valid(r) and r['mode']!='alfven']
    fits=[]
    for case,mode in MODES:
        for n in NS:
            vals=sorted((r for r in data if r['case']==case and r['mode']==mode and int(r['n'])==n),
                        key=lambda r:float(r['mean_dt']))
            if len(vals)<2:continue
            dt=np.array([float(r['mean_dt']) for r in vals]);g=np.array([float(r['gamma_num']) for r in vals]);
            omega=np.array([float(r['omega_num']) for r in vals]);
            ref=float(vals[0]['gamma_ref']);omega_ref=float(vals[0]['omega_ref'])
            slope,inter=np.polyfit(dt,g,1)
            omega_slope,omega_inter=np.polyfit(dt,omega,1)
            p_time=float('nan')
            if len(vals)>=3:
                d1,d2,d3=dt[:3];g1,g2,g3=g[:3]
                if abs(g2-g1)>0:
                    ratio=(g3-g2)/(g2-g1)
                    if ratio>0:
                        func=lambda p:(d3**p-d2**p)/(d2**p-d1**p)-ratio
                        lo,hi=.01,4.
                        flo,fhi=func(lo),func(hi)
                        if flo*fhi<0:
                            for _ in range(60):
                                mid=(lo+hi)/2
                                if func(mid)*flo<0:hi=mid
                                else:lo,flo=mid,func(mid)
                            p_time=(lo+hi)/2
            fits.append({'case':case,'mode':mode,'n':n,'n_dt':len(vals),'time_order_p':p_time,
                         'slope':slope,'gamma_dt0':inter,'gamma_ref':ref,
                         'dt0_relative_error':inter/ref-1,
                         'omega_slope':omega_slope,'omega_dt0':omega_inter,'omega_ref':omega_ref,
                         'omega_dt0_relative_error':omega_inter/omega_ref-1,
                         'min_dt':dt.min(),'max_dt':dt.max()})
    if fits:
        with (out/'time_extrapolated.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fits[0],lineterminator='\n');w.writeheader();w.writerows(fits)
    if not fits:return []
    fig,axs=plt.subplots(1,2,figsize=(7.15,2.8),layout='constrained')
    for n,col,marker in ((48,'#D55E00','s'),(96,'#E69F00','o')):
        vals=sorted((r for r in data if r['case']=='strong' and r['mode']=='fast' and int(r['n'])==n),key=lambda r:float(r['mean_dt']))
        if len(vals)<3:continue
        dt=np.array([float(r['mean_dt']) for r in vals]);g=np.array([float(r['gamma_num']) for r in vals]);
        fit=next(f for f in fits if f['case']=='strong' and f['mode']=='fast' and f['n']==n)
        axs[0].plot(dt,abs(g-fit['gamma_dt0']),marker+'-',ms=4.2,color=col,
                    markerfacecolor='white' if n==48 else col,zorder=4 if n==48 else 3,
                    label=f'$N_1={n}$, p={fit["time_order_p"]:.2f}')
    if axs[0].lines:
        first=axs[0].lines[0];dtguide=np.array([min(first.get_xdata()),max(first.get_xdata())]);axs[0].plot(dtguide,.78*first.get_ydata()[0]*(dtguide/dtguide[0]),'k--',lw=1,label=r'$\Delta t^1$ guide')
    axs[0].set_xscale('log');axs[0].set_yscale('log')
    axs[0].set(xlabel=r'measured mean $\Delta t$',ylabel=r'$|\Gamma_{\rm num}-\Gamma(\Delta t\to0)|$',
               title='(a) Fixed-grid time error')
    axs[0].grid(alpha=.15,which='both');axs[0].legend(frameon=False,fontsize=6.5)
    for case,mode in MODES:
        vals=sorted((f for f in fits if f['case']==case and f['mode']==mode),key=lambda f:f['n'])
        if len(vals)<2:continue
        nn=np.array([v['n'] for v in vals]);yy=np.array([abs(v['dt0_relative_error']) for v in vals])
        axs[1].plot(nn,yy,'-o',ms=3,color=COLORS[(case,mode)],label=f'{case} {mode}')
    guide_n=np.array([n for n in NS if any(f['n']==n for f in fits)])
    anchor=next((abs(f['dt0_relative_error']) for f in fits if
                 f['case']=='strong' and f['mode']=='fast' and f['n']==192),.01)
    axs[1].plot(guide_n,anchor*(guide_n/192)**-2,':',color='#777777',lw=1.3,label='$N_1^{-2}$ guide')
    axs[1].set_xscale('log',base=2);axs[1].set_yscale('log');axs[1].set_xticks(guide_n,[str(n) for n in guide_n])
    axs[1].set(xlabel='$N_1$',ylabel=r'$|\Gamma(\Delta t\to0)/\Gamma_{\rm lin}-1|$',title='(b) Spatial error after time extrapolation')
    axs[1].grid(alpha=.15,which='both');axs[1].legend(frameon=False,fontsize=6.7,ncol=2)
    save(fig,out,'figure_7_time_space_orders')
    fig,ax=plt.subplots(figsize=(4.3,2.8),layout='constrained')
    for case,mode in MODES:
        vals=sorted((f for f in fits if f['case']==case and f['mode']==mode),key=lambda f:f['n'])
        if len(vals)<2:continue
        nn=np.array([v['n'] for v in vals]);yy=np.array([abs(v['omega_dt0_relative_error']) for v in vals])
        ax.plot(nn,yy,'-o',ms=3,color=COLORS[(case,mode)],label=f'{case} {mode}')
    anchor=next((abs(f['omega_dt0_relative_error']) for f in fits if
                 f['case']=='strong' and f['mode']=='fast' and f['n']==192),.001)
    ax.plot(guide_n,anchor*(guide_n/192)**-2,':',
            color='#777777',lw=1.3,label='$N_1^{-2}$ guide')
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(guide_n,[str(n) for n in guide_n])
    ax.set(xlabel='$N_1$',ylabel=r'$|\omega(\Delta t\to0)/\omega_{\rm lin}-1|$',
           title='Spatial phase error after time extrapolation')
    ax.grid(alpha=.15,which='both');ax.legend(frameon=False,fontsize=6.5,ncol=2)
    save(fig,out,'figure_7b_phase_spatial')
    return fits

def plot_highres_orders(out,summary,fits):
    """Paper candidate: fixed-grid time order and time-extrapolated spatial error."""
    if not all(any(f['case']==case and f['mode']==mode and f['n']==768 and
                   f['n_dt']>=3 for f in fits) for case,mode in MODES):
        return
    data=[r for r in summary if valid(r)]
    fig,axs=plt.subplots(1,2,figsize=(7.15,2.8),layout='constrained')
    for case,mode in MODES:
        fit=next(f for f in fits if f['case']==case and f['mode']==mode and f['n']==768)
        vals=sorted((r for r in data if r['case']==case and r['mode']==mode and
                     int(r['n'])==768),key=lambda r:float(r['mean_dt']))
        dt=np.array([float(r['mean_dt']) for r in vals])
        excess=np.array([abs(float(r['gamma_num'])-fit['gamma_dt0'])/fit['gamma_ref'] for r in vals])
        axs[0].plot(dt,excess,'-o',ms=3.2,color=COLORS[(case,mode)],
                    label=f'{case} {mode} ($p={fit["time_order_p"]:.2f}$)')
        sfits=sorted((f for f in fits if f['case']==case and f['mode']==mode and
                      f['n']>=192 and f['n_dt']>=2),key=lambda f:f['n'])
        n=np.array([f['n'] for f in sfits])
        err=np.array([abs(f['dt0_relative_error']) for f in sfits])
        axs[1].plot(n,err,'-',lw=1.2,color=COLORS[(case,mode)],
                    label=f'{case} {mode}')
        for f,x,y in zip(sfits,n,err):
            axs[1].plot(x,y,'o',ms=4,color=COLORS[(case,mode)],
                        markerfacecolor=COLORS[(case,mode)] if f['n_dt']>=3 else 'white')
    guide_dt=np.array(axs[0].lines[0].get_xdata())
    anchor=np.array(axs[0].lines[0].get_ydata())[0]
    axs[0].plot(guide_dt,anchor*(guide_dt/guide_dt[0]),'k--',lw=1,
                label=r'$Delta t^1$ guide')
    sf=next(f for f in fits if f['case']=='strong' and f['mode']=='fast' and f['n']==768)
    guide_n=np.array([192,384,768,1536])
    axs[1].plot(guide_n,abs(sf['dt0_relative_error'])*(guide_n/768)**-2,
                'k--',lw=1,label=r'$N_1^{-2}$ guide')
    for ax in axs:
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.grid(alpha=.15,which='both')
    axs[0].set(xlabel=r'measured mean $Delta t$ at $N_1=768$',
               ylabel=r'$|\Gamma(\Delta t)-\Gamma_0|/\Gamma_{\rm lin}$',
               title='(a) Fixed-grid time error')
    axs[1].set(xlabel=r'$N_1$',
               ylabel=r'$|\Gamma_0/\Gamma_{\rm lin}-1|$',
               title='(b) Spatial residual after time extrapolation')
    axs[1].set_xticks(guide_n,[str(n) for n in guide_n])
    axs[0].legend(frameon=False,fontsize=6.0,ncol=1)
    axs[1].legend(frameon=False,fontsize=6.0,ncol=2)
    save(fig,out,'paper_candidate_3d_magnetosonic_orders')

def plot_slices(out):
    src=next((HERE/f'slices_strong_fast_n{n}.npz' for n in (384,192)
              if (HERE/f'slices_strong_fast_n{n}.npz').exists()),None)
    if src is None:return
    z=np.load(src);setup=json.loads(str(z['setup']))
    lengths=np.array(setup['lengths']);x1=z['x1'];x2=z['x2'];x3=z['x3']
    iy=int(z['y_index']);iz=int(z['z_index'])
    coeff=complex(*setup['coefficients']['rho']);s=complex(*setup['s_physical'])*setup['time_unit_s']
    n=setup['n'];full=np.prod(np.sinc(np.array((1/n,2/n,3/n))))
    scale=setup['amplitude']*full*abs(coeff)
    fig,axs=plt.subplots(2,3,figsize=(7.2,4.65),layout='constrained')
    for row,(tag,xv,fixed,extent) in enumerate((('xy',x2,x3[iz],[0,lengths[0],0,lengths[1]]),
                                                ('xz',x3,x2[iy],[0,lengths[0],0,lengths[2]]))):
        initial=z[f'rho_{tag}_initial'];final=z[f'rho_{tag}_final']
        if tag=='xy':phase=x1[None,:]/lengths[0]+xv[:,None]/lengths[1]+fixed/lengths[2]
        else:phase=x1[None,:]/lengths[0]+fixed/lengths[1]+xv[:,None]/lengths[2]
        ref=1+setup['amplitude']*full*np.real(coeff*np.exp(s*float(z['t1'])+2j*np.pi*phase))
        images=((initial-1)/scale,(final-1)/scale,(final-ref)/scale)
        for col,arr in enumerate(images):
            lim=1 if col<2 else max(.02,np.max(abs(images[2])))
            im=axs[row,col].imshow(arr,origin='lower',extent=extent,aspect='auto',
                                   cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
            axs[row,col].set_xlabel('$x_1$')
            if col==0:axs[row,col].set_ylabel('$x_2$' if tag=='xy' else '$x_3$')
            if row==0:axs[row,col].set_title((r'initial $\delta\rho$',r'final $\delta\rho$','final − linear theory')[col])
            fig.colorbar(im,ax=axs[row,col],fraction=.05,pad=.02)
    save(fig,out,'figure_1b_3d_slices')

def plot_purity(root,out):
    src=root/'mode_purity.csv'
    if not src.exists():return
    data=rows(src)
    fig,ax=plt.subplots(figsize=(4.4,2.9),layout='constrained')
    for case,mode in MODES+(('strong','alfven'),):
        vals=sorted((r for r in data if r['case']==case and r['mode']==mode),key=lambda x:int(x['n']))
        if not vals:continue
        nn=np.array([int(r['n']) for r in vals]);yy=np.array([float(r['initial_mode_leakage_l2']) for r in vals])
        ax.plot(nn,yy,'-o',ms=3.2,color=COLORS.get((case,mode),'#444444'),label=f'{case} {mode}')
    n=np.array([48,96,192,384]);ax.plot(n,.003*(n/48)**-2,':',color='#777777',lw=1.2,label='$N_1^{-2}$ guide')
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(n,[str(v) for v in n])
    ax.set(xlabel='$N_1$',ylabel='initial eigenmode leakage / target amplitude',
           title='3D CT initialization purity')
    ax.grid(alpha=.15,which='both');ax.legend(frameon=False,fontsize=6.9,ncol=2)
    save(fig,out,'figure_8_mode_purity')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,default=HERE/'results')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    summary=rows(a.root/'summary.csv')
    plot_geometry(a.out)
    plot_slices(a.out)
    high=plot_profiles(a.root,a.out)
    plot_times(a.root,a.out)
    plot_convergence(a.root,a.out,summary)
    plot_alfven(a.root,a.out,summary)
    plot_paper_candidate(a.out,summary)
    plot_alfven_time(a.root,a.out)
    fits=plot_orders(a.root,a.out,summary)
    plot_highres_orders(a.out,summary,fits)
    plot_purity(a.root,a.out)
    print('profile N',high,'figures',len(list(a.out.glob('*.pdf'))))
if __name__=='__main__':main()
