#!/usr/bin/env python3
"""Paper-style diagnostic figures for the 15-direction WOR-216 rotation matrix."""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from analyze_rotation import exact
from analyze_oblique import D_COEFF


def read(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def style():
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.labelsize':10,
        'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,
        'legend.fontsize':8,'lines.linewidth':1.35,'axes.linewidth':.9,
        'pdf.fonttype':42,'savefig.dpi':220})


def save(fig,path):
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'),bbox_inches='tight',dpi=220)
    plt.close(fig)


def vector(row):
    return tuple(int(row[f'mode_n{i}']) for i in (1,2,3))


def lengths(row):
    return tuple(float(row[f'length{i}']) for i in (1,2,3))


def label(mode,length):
    active=[f'{"xyz"[i]}{"+" if mode[i]>0 else "−"}' for i in range(3) if mode[i]]
    if len(active)==1:return active[0][0]
    long_axis=next(i for i,l in enumerate(length) if l>1)
    return active[0]+active[1]+f'  ($L_{"xyz"[long_axis]}=1.75$)'


def matrix(rows,out):
    available=sorted(set(int(r['root_n']) for r in rows))
    for n in reversed(available):
        subset=[r for r in rows if int(r['root_n'])==n]
        modes=sorted({(vector(r),lengths(r)) for r in subset})
        if len(modes)==15 and len(subset)==105:break
    else:return
    by={(vector(r),lengths(r),int(r['slab_normal']),r['kind']):r for r in subset}
    on=np.full((len(modes),3),np.nan); ratio=on.copy()
    for i,key in enumerate(modes):
        for normal in (1,2,3):
            a=by.get((*key,normal,'smr_on'))
            b=by.get((*key,normal,'smr_off'))
            if a and b:
                on[i,normal-1]=float(a['L1'])
                ratio[i,normal-1]=float(b['L1'])/float(a['L1'])
    fig,axs=plt.subplots(1,2,figsize=(8.0,7.0),constrained_layout=True)
    data=[np.log10(on),np.log10(ratio)]
    cmaps=['viridis','coolwarm']
    titles=[r'SMR on: $\log_{10} L_1$',r'$\log_{10}(L_{1,\rm off}/L_{1,\rm on})$']
    for ax,values,cmap,title in zip(axs,data,cmaps,titles):
        im=ax.imshow(values,aspect='auto',cmap=cmap,interpolation='nearest')
        ax.set_title(title)
        ax.set_xticks(range(3),['x','y','z'])
        ax.set_xlabel('Slab normal')
        ax.set_yticks(range(len(modes)),[label(*m) for m in modes],fontsize=8)
        for i in range(len(modes)):
            for j in range(3):
                if np.isfinite(values[i,j]):
                    ink=('black' if values[i,j]>-5.65 else 'white') if cmap=='viridis' else 'black'
                    ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',fontsize=7,color=ink)
        fig.colorbar(im,ax=ax,shrink=.82,pad=.02)
    fig.suptitle(f'Near-30 degree periodic modes; root N={n}; finest N={2*n}')
    save(fig,out/'orientation_matrix')


def convergence(rows,out):
    cases=[((1,0,0),(1.,1.,1.),1,'axis: normal'),
           ((1,0,0),(1.,1.,1.),2,'axis: tangential'),
           ((1,1,0),(1.,1.75,1.),1,'tilted: primary normal'),
           ((1,1,0),(1.,1.75,1.),2,'tilted: secondary normal'),
           ((1,1,0),(1.,1.75,1.),3,'tilted: inactive normal')]
    kinds=('uniform','smr_on','smr_off')
    colors={'uniform':'#243f6b','smr_on':'#b24435','smr_off':'#788338'}
    markers={'uniform':'o','smr_on':'s','smr_off':'^'}
    fig,axs=plt.subplots(2,3,figsize=(9.4,5.8),constrained_layout=True)
    for ax,(mode,box,normal,title) in zip(axs.flat,cases):
        for kind in kinds:
            candidates=[r for r in rows if vector(r)==mode and lengths(r)==box
                        and r['kind']==kind and (kind=='uniform' or int(r['slab_normal'])==normal)]
            candidates.sort(key=lambda r:int(r['root_n']))
            if candidates:
                x=np.array([2*int(r['root_n']) for r in candidates])
                y=np.array([float(r['L1']) for r in candidates])
                ax.loglog(x,y,color=colors[kind],marker=markers[kind],label=kind)
                if len(x)>=2:
                    orders=[math.log(y[j]/y[j+1])/math.log(x[j+1]/x[j])
                            for j in range(len(x)-1)]
                    text_value=','.join(f'{q:.2f}' for q in orders)
                    ax.text(.05,.03+list(kinds).index(kind)*.11,f'{kind}: p={text_value}',
                            transform=ax.transAxes,fontsize=7,color=colors[kind])
        ax.set_title(title); ax.set_xlabel('Finest cells per unit length')
        ax.set_ylabel(r'Volume-weighted $L_1$')
        ax.grid(True,which='both',alpha=.22)
    axs.flat[-1].axis('off')
    handles,labels=axs.flat[0].get_legend_handles_labels()
    axs.flat[-1].legend(handles,labels,loc='center')
    fig.suptitle('Analytic backward-Euler cell-average reference')
    save(fig,out/'spatial_convergence')


def symmetry(orbits,out):
    if not orbits:return
    fig,ax=plt.subplots(figsize=(6.6,3.7),constrained_layout=True)
    kinds=('uniform','smr_on','smr_off')
    colors={'uniform':'#243f6b','smr_on':'#b24435','smr_off':'#788338'}
    markers={'uniform':'o','smr_on':'s','smr_off':'^'}
    ns=sorted({int(r['root_n']) for r in orbits})
    for kind,offset in zip(kinds,(-.23,0,.23)):
        for i,n in enumerate(ns):
            vals=[float(r['max_rotated_field_difference'])/1e-16
                  for r in orbits if r['kind']==kind and int(r['root_n'])==n]
            if not vals:continue
            x=i+offset
            ax.vlines(x,min(vals),max(vals),color=colors[kind],lw=1.3)
            ax.scatter(x,max(vals),label=kind if i==0 else None,
                       color=colors[kind],marker=markers[kind],s=52,zorder=3)
            ax.text(x,max(vals)+.12,str(len(vals)),color=colors[kind],
                    ha='center',va='bottom',fontsize=7)
    top=max(float(r['max_rotated_field_difference'])/1e-16 for r in orbits)
    ax.set_ylim(-.2,max(3.2,top*1.25));ax.set_xlim(-.55,len(ns)-.45)
    ax.set_xticks(range(len(ns)),[str(n) for n in ns])
    ax.set_xlabel('Root cells per unit length')
    ax.set_ylabel(r'Rotated-field max difference ($10^{-16}$)')
    ax.text(.02,.97,'Whisker: orbit range; number: orbits\nAcceptance limit: $10^{-12}$ (above scale)',
            transform=ax.transAxes,ha='left',va='top',fontsize=8)
    ax.grid(True,axis='y',alpha=.2);ax.legend(frameon=False,ncol=3,loc='lower center')
    save(fig,out/'rotation_overlap')


def normal_flux(rows,out):
    fig,ax=plt.subplots(figsize=(6.3,3.7),constrained_layout=True)
    examples=[((1,0,0),(1.,1.,1.),2,'axis wave'),
              ((1,1,0),(1.,1.75,1.),3,'tilted wave')]
    for mode,box,normal,name in examples:
        for kind,ls,marker in (('smr_on','-','o'),('smr_off','--','s')):
            sample=[r for r in rows if vector(r)==mode and lengths(r)==box
                    and int(r['slab_normal'])==normal and r['kind']==kind
                    and r['subface_abs_mean_over_DAk']]
            sample.sort(key=lambda r:int(r['root_n']))
            if sample:
                ax.loglog([2*int(r['root_n']) for r in sample],
                          [float(r['subface_abs_mean_over_DAk']) for r in sample],
                          ls=ls,marker=marker,label=f'{name}, {kind}')
    ax.set_xlabel('Finest cells per unit length')
    ax.set_ylabel('Unwanted normal flux / reference flux')
    ax.set_title('Zero-analytic-normal-flux control')
    ax.grid(True,which='both',alpha=.25);ax.legend(frameon=False,fontsize=8)
    save(fig,out/'spurious_normal_flux')


def map_from_hdf(row, error):
    n=int(row['root_n']);mode=vector(row);box=lengths(row)
    shape=tuple(round(2*n*l) for l in box)
    result=np.full(shape,np.nan)
    run=Path(row['run_path'])
    hist=np.atleast_2d(np.loadtxt(next(run.glob('*.hst')),comments='#'))
    rate=D_COEFF*(2*math.pi)**2*sum((v/l)**2 for v,l in zip(mode,box))
    decay=float(np.prod(1/(1+rate*np.diff(hist[:,0]))))
    with h5py.File(sorted(run.glob('*.fields.*.athdf'))[-1]) as h:
        names=[q.decode() if isinstance(q,bytes) else q for q in h.attrs['VariableNames']]
        index=names.index('Er')
        for b in range(len(h['Levels'])):
            edges=[np.asarray(h[f'x{axis}f'][b],dtype=float) for axis in (1,2,3)]
            reference,_,_=exact(edges,mode,box,decay)
            values=np.asarray(h['user_out_var'][index,b],dtype=float)
            block=(values-reference if error else values).transpose(2,1,0)
            repeat=round((edges[0][1]-edges[0][0])*2*n)
            if repeat==2:
                for axis in range(3):block=np.repeat(block,2,axis=axis)
            start=[round(edge[0]*2*n) for edge in edges]
            result[tuple(slice(i,i+s) for i,s in zip(start,block.shape))]=block
    if not np.isfinite(result).all():raise ValueError(f'incomplete map: {run}')
    return result


def spatial_maps(rows,out):
    n=min(int(r['root_n']) for r in rows)
    cases=[((1,1,0),(1.,1.75,1.),1,'$x$–$y$; slab normal $x$'),
           ((0,1,1),(1.,1.,1.75),2,'$y$–$z$; slab normal $y$')]
    selected=[]
    for mode,box,normal,title in cases:
        configs={kind:next((r for r in rows if vector(r)==mode and lengths(r)==box
                            and int(r['root_n'])==n and r['kind']==kind
                            and (kind=='uniform' or int(r['slab_normal'])==normal)),None)
                 for kind in ('uniform','smr_on','smr_off')}
        if not all(configs.values()):return
        selected.append((mode,normal,title,configs))
    data=[]
    for mode,normal,title,configs in selected:
        fields={kind:map_from_hdf(row,True) for kind,row in configs.items()}
        final=map_from_hdf(configs['smr_on'],False)
        def plane(a):
            return (a[:,:,a.shape[2]//2].T if normal==1
                    else a[a.shape[0]//2,:,:].T)
        data.append((title,plane(final),{kind:plane(v) for kind,v in fields.items()}))
    maxerr=max(float(np.max(abs(v))) for _,_,d in data for v in d.values())
    floor=maxerr*1e-6
    norm=LogNorm(vmin=floor,vmax=maxerr)
    fig,axs=plt.subplots(2,4,figsize=(11.3,6.0),constrained_layout=True)
    positive=negative=None
    for i,(title,final,errors) in enumerate(data):
        for j,(name,field) in enumerate((('final $E_r$',final),
                 ('uniform error',errors['uniform']),('SMR on error',errors['smr_on']),
                 ('SMR off error',errors['smr_off']))):
            ax=axs[i,j]
            if j==0:
                ax.imshow(field,origin='lower',extent=(0,1,0,1.75),
                    cmap='viridis',vmin=.95,vmax=1.05,
                    interpolation='nearest',aspect='auto')
            else:
                # Separate logarithmic scales keep the signs visible without
                # misrepresenting a zero-valued signed logarithm.
                positive=ax.imshow(np.ma.masked_less_equal(field,floor),origin='lower',
                    extent=(0,1,0,1.75),cmap='Reds',norm=norm,
                    interpolation='nearest',aspect='auto')
                negative=ax.imshow(np.ma.masked_less_equal(-field,floor),origin='lower',
                    extent=(0,1,0,1.75),cmap='Blues',norm=norm,
                    interpolation='nearest',aspect='auto')
            for face in (.25,.75):ax.axvline(face,c='k',ls='--',lw=.8,alpha=.7)
            ax.set_title(name);ax.set_xlabel('$x$' if i==0 else '$y$')
            if j==0:ax.set_ylabel(title+'\n'+('$y$' if i==0 else '$z$'))
    fig.colorbar(axs[0,0].images[0],ax=axs[:,0],shrink=.68,label='$E_r$')
    fig.colorbar(positive,ax=axs[:,1:],shrink=.56,pad=.02,
                 label='Positive cell-average error (log)')
    fig.colorbar(negative,ax=axs[:,1:],shrink=.56,pad=.02,
                 label='Magnitude of negative error (log)')
    save(fig,out/'rotated_spatial_error')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--orbits',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);style()
    rows=read(a.summary);orbits=read(a.orbits) if a.orbits.exists() else []
    matrix(rows,a.out);convergence(rows,a.out)
    symmetry(orbits,a.out);normal_flux(rows,a.out)
    spatial_maps(rows,a.out)

if __name__=='__main__':main()
