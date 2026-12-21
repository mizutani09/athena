#!/usr/bin/env python3
"""Reduce oblique 3D runs from compact Fourier histories and selected HDF fields."""
import argparse,csv,json,re
from pathlib import Path
import numpy as np

NMODE=np.array((1,2,3))
VARS=('rho','press','vel1','vel2','vel3','Er','Bcc1','Bcc2','Bcc3')

def profile(path,setup,bins=None):
    import h5py
    coeff=setup['coefficients']; s=complex(*setup['s_physical'])*setup['time_unit_s']
    lengths=np.array(setup['lengths'] if 'lengths' in setup else [setup['side']]*3); numbers=np.array(setup['wave_numbers']); n=setup['n']; tlim=setup['tlim']
    grid=np.array(setup.get('grid',[n,n,n])); bins=n if bins is None else bins
    weights=n*numbers//grid; assert np.all(weights*grid==n*numbers)
    center_offset=weights.sum()//2; assert weights.sum()%2==0
    out={}
    snapshots=sorted(path.glob('narechania_oblique3d.prim.*.athdf'))
    if not snapshots:return out
    for tag,filename in (('initial',snapshots[0].name),
                         ('final',snapshots[-1].name)):
        fpath=path/filename
        if not fpath.exists():continue
        count=np.zeros(bins)
        sums={q:np.zeros(bins) for q in VARS}
        fourier={q:0j for q in VARS}
        mean={q:0. for q in VARS}
        ncell=0
        with h5py.File(fpath) as f:
            time=float(f.attrs['Time'])
            for b in range(f.attrs['NumMeshBlocks']):
                xx=f['x1v'][b][None,None,:]
                yy=f['x2v'][b][None,:,None]
                zz=f['x3v'][b][:,None,None]
                phi=numbers[0]*xx/lengths[0]+numbers[1]*yy/lengths[1]+numbers[2]*zz/lengths[2]
                phase=2*np.pi*phi
                loc=np.asarray(f['LogicalLocations'][b],dtype=int)
                bs=np.asarray(f.attrs['MeshBlockSize'],dtype=int)
                ii=loc[0]*bs[0]+np.arange(bs[0])[None,None,:]
                jj=loc[1]*bs[1]+np.arange(bs[1])[None,:,None]
                kk=loc[2]*bs[2]+np.arange(bs[2])[:,None,None]
                ibin=(weights[0]*ii+weights[1]*jj+weights[2]*kk+center_offset)%bins
                ephase=np.exp(-1j*phase).ravel()
                prim=f['prim'][:,b]
                bb=f['B'][:,b]
                fields=list(prim)+list(bb)
                count+=np.bincount(ibin.ravel(),minlength=bins)
                for q,arr in zip(VARS,fields):
                    flat=np.asarray(arr).ravel()
                    sums[q]+=np.bincount(ibin.ravel(),weights=flat,minlength=bins)
                    fourier[q]+=np.dot(flat,ephase)
                    mean[q]+=flat.sum()
                ncell+=phase.size
        rows=[]
        for i in range(bins):
            if count[i]==0:continue
            row={'phase':i/bins,'time':time}
            for q in VARS:row[q]=sums[q][i]/count[i]
            rows.append(row)
        with (path/f'profile_{tag}.csv').open('w',newline='') as g:
            writer=csv.DictWriter(g,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        out[tag]={'time':time,'fourier':{q:[(2*v/ncell).real,(2*v/ncell).imag]
                                         for q,v in fourier.items()},
                  'mean':{q:v/ncell for q,v in mean.items()}}
    return out

def analyze(path,with_profile):
    setup=json.loads((path/'setup.json').read_text())
    file=path/'narechania_oblique3d.hst'
    if not file.exists() or not (path/'complete.txt').exists():return None
    h=np.loadtxt(file,comments='#',ndmin=2)
    # Athena++ appends to an existing HST file when an incomplete queue run is
    # repeated from t=0. Use only the final monotone segment, whose run.log
    # and complete.txt belong to the successful execution.
    resets=np.flatnonzero(np.diff(h[:,0])<=0)
    prior_history_rows=int(resets[-1]+1) if len(resets) else 0
    h=h[prior_history_rows:]
    mode=setup['mode'];kind='ma' if mode=='alfven' else 'rho'
    start={'rho':17,'er':19,'ma':21}[kind]
    q=h[:,start]+1j*h[:,start+1]
    good=(np.abs(q)>max(1e-16,abs(q[0])*1e-5))
    if good.sum()<5:return None
    t=h[:,0]
    log=(path/'run.log').read_text()
    completed=re.search(r'time=[0-9.eE+-]+ cycle=(\d+)\s+tlim=',log)
    cycles=int(completed.group(1)) if completed else 0
    fit_amp=np.polyfit(t[good],np.log(abs(q[good])),1)[0]
    fit_phase=np.polyfit(t[good],np.unwrap(np.angle(q[good])),1)[0]
    s_ref=complex(*setup['s_physical'])*setup['time_unit_s']
    s_fit=complex(fit_amp,fit_phase)
    end=q[-1]/q[0]
    total=h[:,9]+h[:,15]
    row={'run':path.name,'case':setup['case'],'mode':mode,'n':setup['n'],
         'cfl':setup['cfl'],'mean_dt':t[-1]/cycles if cycles else np.median(h[:,1]),
         'prior_history_rows':prior_history_rows,
         'cycles':cycles,
         'n_times':len(t),'time_final':t[-1],
         'gamma_ref':-s_ref.real,'gamma_num':-s_fit.real,
         'omega_ref':-s_ref.imag,'omega_num':-s_fit.imag,
         'gamma_rel_error':((-s_fit.real)/(-s_ref.real)-1) if abs(s_ref.real)>1e-10 else '',
         'omega_rel_error':((-s_fit.imag)/(-s_ref.imag)-1),
         'amplitude_error_final':abs(abs(end)-abs(np.exp(s_ref*t[-1]))),
         'amplitude_final_ratio':abs(end),'amplitude_ref_ratio':abs(np.exp(s_ref*t[-1])),
         'phase_final_error_rad':np.angle(end*np.exp(-s_ref*t[-1])),
         'mass_drift':max(abs(h[:,2]/h[0,2]-1)),
         'total_energy_drift':max(abs(total/total[0]-1)),
         'divb_max':max(h[:,16]),'tlim':setup['tlim'],
         'newton_failed':sum(x not in ('converged','dt_zero_initialization') for x in re.findall(r'\[NR\] status=([a-z_]+)',log)),
         'newton_converged':len(re.findall(r'\[NR\] status=converged',log)),
         'fgmres_max_relative_residual':max([float(x) for x in re.findall(r'\[LINEAR_FGMRES\] iterations=\d+ relative_residual=([0-9.eE+-]+)',log)] or [float('nan')]),
         'initial_q_abs':abs(q[0])}
    with (path/'fourier_timeseries.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(('time','amplitude_ratio','phase_relative_rad','ref_amplitude_ratio','ref_phase_rad'))
        for ti,qi in zip(t,q):
            ratio=qi/q[0]
            ref=np.exp(s_ref*ti)
            w.writerow((ti,abs(ratio),np.angle(ratio/ref),abs(ref),np.angle(ref)))
    if with_profile:
        row['profiles']=profile(path,setup)
        (path/'profiles_metadata.json').write_text(json.dumps(row['profiles'],indent=2))
        del row['profiles']
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--profile',action='store_true')
    args=p.parse_args();rows=[]
    for d in sorted(args.root.glob('*_n*_cfl*')):
        try:
            row=analyze(d,args.profile)
            if row:rows.append(row)
        except Exception as ex:print('FAILED',d,repr(ex))
    if rows:
        with (args.root/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('completed',len(rows))
    for row in rows:
        print(row['run'],'dt',row['mean_dt'],'gamma_error',row['gamma_rel_error'],
              'omega_error',row['omega_rel_error'],'divB',row['divb_max'])
if __name__=='__main__':main()
