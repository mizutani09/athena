#!/usr/bin/env python3
"""Spatial error budget of saved high-R/10x opacity SMR and uniform runs."""
import csv
import importlib.util
from pathlib import Path

import h5py
import numpy as np

here = Path(__file__).resolve().parent
results = here / 'results'
spec = importlib.util.spec_from_file_location('reference', here / 'analyze_highR_reference.py')
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
root = Path('/home/kosuke/simulation/wor216_highR_varcoeff10_20261212')
direct = Path('/home/kosuke/simulation/wor216_direct_face_main_20261212/varcoeff10')
outer = Path('/home/kosuke/simulation/wor216_error_focus_20261212')
ref64 = ref.uniform_array(root / 'uniform/n64', 64)
ref128 = ref.uniform_array(root / 'uniform/n128', 128)
case_dirs = {
    'uniform_N32': root / 'uniform/n32',
    'uniform_N64': root / 'uniform/n64',
    'current_smr': root / 'main/current',
    'cellavg_pi_smr': root / 'main/cellavg_pi',
    'cubic_smr': root / 'main/cubic',
    'direct_smr': direct / 'direct_post0',
    'outer_current_smr': outer / 'current',
    'outer_cellavg_pi_smr': outer / 'cellavg_pi',
}
rows = []
for case, directory in case_dirs.items():
    path = sorted(directory.glob('*.fields.*.athdf'))[-1]
    acc = np.zeros((4,7,7))
    signed = np.zeros_like(acc)
    volumes = np.zeros_like(acc)
    refined = np.zeros_like(acc)
    with h5py.File(path) as h:
        names = [v.decode() if isinstance(v, bytes) else v for v in h.attrs['VariableNames']]
        er_index = names.index('Er')
        if abs(float(h.attrs['Time'])-3e-7)>1e-14:
            raise ValueError((case,h.attrs['Time']))
        for b, level in enumerate(h['Levels'][:]):
            er = np.asarray(h['user_out_var'][er_index,b])
            target = ref.average_to_block(ref128,128,h,b)
            diff = er-target
            widths = [float(h[f'x{a}f'][b,1]-h[f'x{a}f'][b,0]) for a in (1,2,3)]
            vol = np.prod(widths)
            ix,iy,iz = [int(np.floor(float(h[f'x{a}f'][b,0])*4+1e-10))
                        for a in (1,2,3)]
            if not (0<=ix<4 and 0<=iy<7 and 0<=iz<7):
                raise ValueError((case,b,ix,iy,iz))
            acc[ix,iy,iz] += float(np.abs(diff).sum()*vol)
            signed[ix,iy,iz] += float(diff.sum()*vol)
            volumes[ix,iy,iz] += float(diff.size*vol)
            refined[ix,iy,iz] += float(level>h['Levels'][:].min()) * diff.size*vol
    if not np.allclose(volumes, .25**3, atol=1e-12):
        raise ValueError((case,volumes.min(),volumes.max()))
    for ix in range(4):
        for iy in range(7):
            for iz in range(7):
                rows.append(dict(case=case,root_block_x=ix,root_block_y=iy,root_block_z=iz,
                                 x_center=(ix+.5)*.25,y_center=(iy+.5)*.25,z_center=(iz+.5)*.25,
                                 abs_error_integral=acc[ix,iy,iz],
                                 mean_absolute_error=acc[ix,iy,iz]/volumes[ix,iy,iz],
                                 signed_error_integral=signed[ix,iy,iz],
                                 refined_volume_fraction=refined[ix,iy,iz]/volumes[ix,iy,iz]))
    print(case,'global_L1',acc.sum()/3.0625,'x_integral',acc.sum(axis=(1,2)),
          'outside_fraction',(acc[0].sum()+acc[3].sum())/acc.sum())
out=results/'highR_varcoeff10_error_blocks_20261212.csv'
with out.open('w',newline='') as f:
    writer=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
best=[r for r in rows if r['case']=='cellavg_pi_smr' and
      r['root_block_x'] in (0,3)]
best.sort(key=lambda r:r['abs_error_integral'],reverse=True)
for count in (5,10,20,30,40):
    print('top',count,'coarse_block_error_share',
          sum(r['abs_error_integral'] for r in best[:count]) /
          sum(r['abs_error_integral'] for r in best))
