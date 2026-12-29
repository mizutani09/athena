#!/usr/bin/env python3
"""Volume-weighted leaf analysis of the four factorial pulse runs."""
import csv
from pathlib import Path
import re
import h5py
import numpy as np

HERE=Path(__file__).resolve().parent


def load(tag, last=True):
    paths=sorted((HERE/'raw'/tag).glob('*.volume.*.athdf'))
    if len(paths)<2:raise RuntimeError(f'missing HDF5 volumes for {tag}')
    with h5py.File(paths[-1 if last else 0]) as f:
        q=f['prim'][:]
        levels=f['Levels'][:]
        loc=f['LogicalLocations'][:]
        t=float(f.attrs['Time'])
        root=int(f.attrs['RootGridSize'][0])
    order=sorted(range(len(levels)),key=lambda i:(int(levels[i]),*map(int,loc[i])))
    return q[:,order],levels[order],loc[order],t,root


def load_magnetic(tag, last=True):
    paths=sorted((HERE/'raw'/tag).glob('*.volume.*.athdf'))
    with h5py.File(paths[-1 if last else 0]) as f:
        if 'B' not in f:return None
        levels=f['Levels'][:];loc=f['LogicalLocations'][:]
        order=sorted(range(len(levels)),key=lambda i:(int(levels[i]),*map(int,loc[i])))
        return f['B'][:][:,order]


def weights(levels,root):
    return (64./root/2.**levels.astype(float))**3


def weighted_mean(a,w):
    # a has shape [block,z,y,x].
    return float(np.sum(a*w[:,None,None,None]) /
                 (np.sum(w)*np.prod(a.shape[1:])))


def assemble(q,loc,root):
    out=np.empty((q.shape[0],root,root,root))
    nz,ny,nx=q.shape[2:]
    for b,(lx,ly,lz) in enumerate(loc):
        out[:,lz*nz:(lz+1)*nz,ly*ny:(ly+1)*ny,lx*nx:(lx+1)*nx]=q[:,b]
    return out


def main():
    rows=list(csv.DictReader((HERE/'pulse_runs.csv').open()))
    summaries=[]; comparisons=[]
    groups={}
    for row in rows:
        if row['success']!='1':continue
        tag=row['tag'];q,lev,loc,t,root=load(tag)
        q0,lev0,loc0,t0,_=load(tag,last=False)
        bfield=load_magnetic(tag);bfield0=load_magnetic(tag,last=False)
        assert np.array_equal(lev,lev0) and np.array_equal(loc,loc0)
        w=weights(lev,root)
        gas=lambda x:x[1]/(5./3.-1.)+.5*x[0]*(x[2]**2+x[3]**2+x[4]**2)
        energy=lambda x,field:gas(x)+x[5]+(
            .5*np.sum(field*field,axis=0) if field is not None else 0.)
        log=(HERE/'raw'/tag/'run.log').read_text()
        nr=[int(v) for v in re.findall(r'\[NR\] status=converged iterations=(\d+)',log)]
        li=[int(v) for v in re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+)',log)]
        lr=[float(v) for v in re.findall(
            r'\[LINEAR_FGMRES\] iterations=\d+ relative_residual=([\deE+.-]+)',log)]
        exceptional=len(re.findall(r'(?:precision_floor_accept|inexact_accept|roundoff_accepted)=1',log))
        hst=next((HERE/'raw'/tag).glob('*.hst'))
        hst_lines=hst.read_text().splitlines()
        header=next(x for x in hst_lines if x.startswith('# [1]'))
        names=re.findall(r'\[\d+\]=([^\s]+)',header)
        hist=np.loadtxt(hst)
        divb=float(np.max(hist[:,names.index('divBmax')])) if 'divBmax' in names else 0.
        max_r=0.; transition_cells=0
        for bi in range(q.shape[1]):
            dx=64./root/2.**int(lev[bi])
            grad=np.gradient(q[5,bi],dx)
            r=np.sqrt(sum(v*v for v in grad))/(.005*1.2*q[0,bi]*q[5,bi])
            max_r=max(max_r,float(np.max(r)))
            transition_cells+=int(np.count_nonzero((r>=5)&(r<=20)))
        summary={**row,'output_dtype':str(q.dtype),
            'time':t,'levels':int(lev.max())+1,
            'blocks':len(lev),'min_rho':float(q[0].min()),
            'min_pressure':float(q[1].min()),'min_Er':float(q[5].min()),
            'Rmax_block_approx':max_r,'R5_20_cells_block_approx':transition_cells,
            'mass_rel':(weighted_mean(q[0],w)-weighted_mean(q0[0],w))/weighted_mean(q0[0],w),
            'energy_rel':(weighted_mean(energy(q,bfield),w)-weighted_mean(energy(q0,bfield0),w))/weighted_mean(energy(q0,bfield0),w),
            'Er_change_l1':weighted_mean(np.abs(q[5]-q0[5]),w),
            'nr_max':max(nr) if nr else -1,
            'nr_total':sum(nr),
            'linear_solves':len(li),'fgmres_total':sum(li),
            'fgmres_max':max(li) if li else -1,
            'fgmres_rel_max':max(lr) if lr else -1,'exceptional_accepts':exceptional}
        summary['divBmax']=divb
        summaries.append(summary)
        key=(int(row['amr']),int(row['n']),int(row.get('rep') or 0),
             int(row.get('block') or 8),float(row.get('B') or 0.))
        groups.setdefault(key,{})[int(row['case'])]=(q,lev,loc,w)
    for (amr,n,rep,block,bfield),cases in groups.items():
        if set(cases)!=set(range(4)):continue
        base_lev=cases[0][1];base_loc=cases[0][2];w=cases[0][3]
        for q,lev,loc,_ in cases.values():
            assert np.array_equal(lev,base_lev) and np.array_equal(loc,base_loc)
        for label,a,b in [('0_to_1',0,1),('0_to_2',0,2),
                          ('1_to_3',1,3),('2_to_3',2,3)]:
            for iv,name in enumerate(('rho','pressure','v1','v2','v3','Er')):
                delta=cases[b][0][iv]-cases[a][0][iv]
                comparisons.append(dict(amr=amr,n=n,rep=rep,block=block,B=bfield,pair=label,
                    field=name,l1=weighted_mean(np.abs(delta),w),
                    linf=float(np.max(np.abs(delta)))))
        interaction=cases[3][0]-cases[2][0]-cases[1][0]+cases[0][0]
        for iv,name in enumerate(('rho','pressure','v1','v2','v3','Er')):
            comparisons.append(dict(amr=amr,n=n,rep=rep,block=block,B=bfield,pair='interaction',
                field=name,l1=weighted_mean(np.abs(interaction[iv]),w),
                linf=float(np.max(np.abs(interaction[iv])))))
    for filename,records in [('pulse_summary.csv',summaries),
                             ('pulse_comparison.csv',comparisons)]:
        with (HERE/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
            w.writeheader();w.writerows(records)
    print('summaries',len(summaries),'comparisons',len(comparisons))


if __name__=='__main__':main()
