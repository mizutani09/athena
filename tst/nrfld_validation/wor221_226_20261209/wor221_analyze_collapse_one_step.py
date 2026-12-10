#!/usr/bin/env python3
"""Analyze sampled first-Schur iterates from the archived second-core state.

Reads XD raw field CSV and the pre-step ATHDF by matching gid and local cell
indices. Writes compact level/property/radial CSV and a diagnostic figure.
Records both the frozen limiter-active face coefficient and an optically thick
opacity-table proxy; they must not be confused.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    if not path.exists() or path.stat().st_size == 0:
        return np.empty((0, 12))
    out = np.loadtxt(path, delimiter=',', ndmin=2)
    if out.shape[1] < 12:
        raise ValueError(f'{path}: expected at least 12 columns')
    return out


def code_key(rows):
    # MeshBlocks in this archived checkpoint have exactly 8^3 active cells.
    return (rows[:, 2].astype(np.int64) * 512 +
            rows[:, 3].astype(np.int64) * 64 +
            rows[:, 4].astype(np.int64) * 8 + rows[:, 5].astype(np.int64))


def interp_opacity(logrho, logtemp, rx, tx, table):
    ir = np.clip(np.searchsorted(rx, logrho, side='right') - 1, 0, len(rx)-2)
    it = np.clip(np.searchsorted(tx, logtemp, side='right') - 1, 0, len(tx)-2)
    ar = np.clip((logrho-rx[ir])/(rx[ir+1]-rx[ir]), 0, 1)
    at = np.clip((logtemp-tx[it])/(tx[it+1]-tx[it]), 0, 1)
    return ((1-ar)*(1-at)*table[ir,it] + ar*(1-at)*table[ir+1,it]
            + (1-ar)*at*table[ir,it+1] + ar*at*table[ir+1,it+1])


def add(acc, key, values):
    item = acc[key]
    item[0] += float(np.sum(values[0]))
    item[1] += float(np.sum(values[1]))
    item[2] += int(values[2])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work', type=Path, default=Path('/work/mizutaniks/wor221_124_collab_20261210'))
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    root = Path('/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116')
    hdf = root/'secondcore_table_gate_20261207/refine_job_358498_stage_3/output/refine_10cycle.prim.00869.athdf'
    opacity = root/'secondcore_table_gate_20261207/tables/semenov_optab_extended_rho_m1p2.h5'
    jobs = {
        'fgmres_mg': args.work/'collapse_fgmres_mg_361461/history',
        'fixed_mg': args.work/'collapse_fixed_mg_361462/history',
        'no_pc': args.work/'collapse_no_pc_361463/history',
        'strict_ref': args.work/'collapse_strict_ref_361464/history',
        'coeff': args.work/'collapse_fgmres_mg_361470/history',
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with h5py.File(hdf) as f:
        names = [v.decode() for v in f.attrs['VariableNames']]
        hydro = f['hydro']
        rho = hydro[names.index('rho_cgs'), :, :, :, :]
        temp = hydro[names.index('Tgas_K'), :, :, :, :]
        levels = f['Levels'][:]
        assert hydro.shape[2:] == (8,8,8)
    with h5py.File(opacity) as f:
        rx = f['axes/log10_density'][:]
        tx = f['axes/log10_temperature'][:]
        kr = f['kappa/log10_rosseland'][:]
    dt = 2.89886049987560608e-7
    length_unit = 1.495978707e13
    c_ph = 2.99792458e10 / np.sqrt(1e-9/1e-18)
    level_acc = defaultdict(lambda: [0.,0.,0])
    property_acc = defaultdict(lambda: [0.,0.,0])
    radial_acc = defaultdict(lambda: [0.,0.,0])
    zero_base_gap = 0.
    ref_count = 0
    method_count = defaultdict(int)
    all_q_actual=[]
    all_q_proxy=[]
    for rank in range(128):
        strict = load(jobs['strict_ref']/f'full_rank{rank}.csv')
        if not len(strict):
            raise RuntimeError(f'missing strict reference rank {rank}')
        ref_iter = int(np.max(strict[:, 1]))
        strict = strict[strict[:, 1] == ref_iter]
        ref_key = code_key(strict)
        order = np.argsort(ref_key)
        ref_key, strict = ref_key[order], strict[order]
        if np.any(np.diff(ref_key) == 0):
            raise RuntimeError(f'duplicate strict reference cell on rank {rank}')
        ref_count += len(strict)
        gid,k,j,i = (strict[:,n].astype(np.int64) for n in [2,3,4,5])
        density = np.maximum(rho[gid,k,j,i].astype(float), 1e-300)
        temperature = np.maximum(temp[gid,k,j,i].astype(float), 1e-300)
        log_kr = interp_opacity(np.log10(density), np.log10(temperature), rx,tx,kr)
        sigma = np.power(10.,log_kr)*density*length_unit
        dx = np.cbrt(strict[:,9])
        q_proxy = c_ph*dt/(3.*sigma*dx*dx)
        coeff = load(jobs['coeff']/f'full_rank{rank}.csv')
        coeff = coeff[coeff[:,1] == 1]
        coeff_key = code_key(coeff)
        coeff_order = np.argsort(coeff_key)
        if coeff.shape[1] != 13 or not np.array_equal(coeff_key[coeff_order],ref_key):
            raise RuntimeError(f'frozen coefficient cell mismatch on rank {rank}')
        q_actual = coeff[coeff_order,12]
        all_q_actual.append(q_actual)
        all_q_proxy.append(q_proxy)
        radius = np.sqrt(np.sum(strict[:,6:9]**2,axis=1))
        level = levels[gid]
        for method in ['fgmres_mg','fixed_mg','no_pc']:
            prefix = 'mg' if method=='fixed_mg' else 'full'
            arr = load(jobs[method]/f'{prefix}_rank{rank}.csv')
            for iteration in np.unique(arr[:,1].astype(int)):
                sub = arr[arr[:,1] == iteration]
                keys = code_key(sub)
                pos = np.searchsorted(ref_key, keys)
                if np.any(pos >= len(ref_key)) or np.any(ref_key[pos] != keys):
                    raise RuntimeError(f'cell mismatch rank={rank} method={method} iter={iteration}')
                zero_base_gap = max(zero_base_gap, float(np.max(np.abs(sub[:,10]-strict[pos,10]))))
                error = (sub[:,10]+sub[:,11])-(strict[pos,10]+strict[pos,11])
                weight = sub[:,9]
                method_count[(method,int(iteration))] += len(sub)
                for lev in np.unique(level[pos]):
                    sel = level[pos] == lev
                    add(level_acc,(method,int(iteration),int(lev)),
                        (weight[sel]*error[sel]**2,weight[sel],np.sum(sel)))
                if method == 'no_pc' and iteration not in [1,20,40,80,88]:
                    continue
                for name,val,edges in [
                    ('rho_cgs',np.log10(density[pos]),np.arange(-22,3,2)),
                    ('Tgas_K',np.log10(temperature[pos]),np.arange(0,7.5,.5)),
                    ('q_frozen_face',np.log10(np.maximum(q_actual[pos],1e-300)),np.arange(-16,17,2)),
                    ('q_thick_proxy',np.log10(np.maximum(q_proxy[pos],1e-300)),np.arange(-16,17,2)),
                ]:
                    bins = np.searchsorted(edges,val,side='right')-1
                    for bin_index in np.unique(bins):
                        sel = bins==bin_index
                        add(property_acc,(method,int(iteration),name,int(bin_index)),
                            (weight[sel]*error[sel]**2,weight[sel],np.sum(sel)))
                rbin = np.floor(4*np.log10(np.maximum(radius[pos],dx[pos]))).astype(int)
                for bin_index in np.unique(rbin):
                    sel = rbin==bin_index
                    add(radial_acc,(method,int(iteration),int(bin_index)),
                        (weight[sel]*error[sel]**2,weight[sel],np.sum(sel)))

    def write(name,header,acc,format_key):
        with (args.output/name).open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(header)
            for key,(sq,vol,count) in sorted(acc.items()):
                w.writerow([*format_key(key),sq,vol,count,np.sqrt(sq/vol) if vol else np.nan])
    write('collapse_level_errors.csv',
          ['method','iteration','level','volume_weighted_error_square','sampled_volume','sampled_cells','error_rms'],
          level_acc,lambda x:x)
    write('collapse_property_bins.csv',
          ['method','iteration','property','log10_bin_index','volume_weighted_error_square','sampled_volume','sampled_cells','error_rms'],
          property_acc,lambda x:x)
    write('collapse_radial_errors.csv',
          ['method','iteration','quarter_decade_radius_bin','volume_weighted_error_square','sampled_volume','sampled_cells','error_rms'],
          radial_acc,lambda x:x)
    with (args.output/'collapse_field_consistency.txt').open('w') as f:
        f.write(f'strict_reference_sampled_cells={ref_count}\n')
        f.write(f'max_initial_frozen_field_difference={zero_base_gap:.17e}\n')
        for (method,iteration),count in sorted(method_count.items()):
            f.write(f'{method} iteration={iteration} sampled_cells={count}\n')
        qa=np.concatenate(all_q_actual);qp=np.concatenate(all_q_proxy)
        f.write('frozen_face_q_quantiles_5_50_95='+','.join(f'{v:.8e}' for v in np.quantile(qa,[.05,.5,.95]))+'\n')
        f.write('thick_proxy_q_quantiles_5_50_95='+','.join(f'{v:.8e}' for v in np.quantile(qp,[.05,.5,.95]))+'\n')

    fig,axes=plt.subplots(1,2,figsize=(10.2,3.8),layout='constrained')
    for method,iteration,color,linestyle in [('no_pc',1,'#d55e00','-'),
                                              ('no_pc',20,'#d55e00','--'),
                                              ('no_pc',88,'#d55e00',':'),
                                              ('fgmres_mg',1,'#0072b2','-'),
                                              ('fixed_mg',1,'#009e73','-')]:
        selected=[(k,v) for k,v in level_acc.items() if k[:2]==(method,iteration)]
        if selected:
            selected.sort(key=lambda x:x[0][2]); x=[k[2] for k,v in selected]
            y=[np.sqrt(v[0]/v[1]) for k,v in selected]
            axes[0].plot(x,y,color=color,ls=linestyle,label=f'{method} k={iteration}')
        selected=[(k,v) for k,v in radial_acc.items() if k[:2]==(method,iteration)]
        if selected:
            selected.sort(key=lambda x:x[0][2]);x=[10**((k[2]+.5)/4) for k,v in selected]
            y=[np.sqrt(v[0]/v[1]) for k,v in selected]
            axes[1].plot(x,y,color=color,ls=linestyle,label=f'{method} k={iteration}')
    axes[0].set(xlabel='AMR level',ylabel='Sampled RMS correction error')
    axes[1].set(xlabel='Radius [code length]',ylabel='Sampled RMS correction error')
    axes[0].set_yscale('log');axes[1].set_yscale('log');axes[1].set_xscale('log')
    axes[0].legend(fontsize=7);axes[1].legend(fontsize=7)
    for ext in ['pdf','png']:
        fig.savefig(args.output/f'collapse_error_distribution.{ext}',dpi=180)
    fig,axes=plt.subplots(1,3,figsize=(11.0,3.5),layout='constrained')
    properties=[('rho_cgs',-22.,2.,r'$\log_{10}(\rho\ [\mathrm{g\,cm^{-3}}])$'),
                ('Tgas_K',0.,.5,r'$\log_{10}(T_\mathrm{gas}\ [\mathrm{K}])$'),
                ('q_frozen_face',-16.,2.,r'$\log_{10}(q_\mathrm{face})$')]
    for ax,(name,origin,step,xlabel) in zip(axes,properties):
        for method,iteration,color,linestyle in [('no_pc',1,'#d55e00','-'),
                                                  ('no_pc',20,'#d55e00','--'),
                                                  ('no_pc',88,'#d55e00',':'),
                                                  ('fgmres_mg',1,'#0072b2','-')]:
            selected=[(k,v) for k,v in property_acc.items()
                      if k[:3]==(method,iteration,name) and v[2]>=10]
            selected.sort(key=lambda x:x[0][3])
            if selected:
                x=[origin+step*(k[3]+.5) for k,v in selected]
                y=[np.sqrt(v[0]/v[1]) for k,v in selected]
                ax.plot(x,y,color=color,ls=linestyle,label=f'{method} k={iteration}')
        ax.set(xlabel=xlabel,ylabel='Sampled RMS correction error')
        ax.set_yscale('log');ax.grid(alpha=.2,which='both')
    axes[0].legend(fontsize=7)
    for ext in ['pdf','png']:
        fig.savefig(args.output/f'collapse_property_correlation.{ext}',dpi=180)
    print('reference cells',ref_count,'maximum base-field gap',zero_base_gap)
    print('output',args.output)


if __name__=='__main__':
    main()
