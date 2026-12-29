#!/usr/bin/env python3
"""Export exact commands, input hashes, and selected double-HDF5 fields."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
RAW=HERE/'raw'
SELECTED=[
    *[f'amr_N32_case{c}_rep1' for c in range(4)],
    *[f'uniform_N32_case{c}_rep1' for c in range(4)],
    'amr_N32_case0_rep5_B0.15','amr_N32_case3_rep5_B0.15',
    'simple_wave_N256_case0','simple_wave_N256_case2',
]
LOGS=[
    'uniform_N64_case0_rep0','uniform_N64_case3_rep0',
    'amr_N32_case0_rep0','amr_N32_case3_rep0',
    'amr_N32_case3_rep5_B0.15','mhd_B0.15_jump0.1_case3',
    'fourier_long_R10_case0','fourier_long_R10_case3',
    'production_case3','production_hlld',
]


def main():
    binaries={}
    for name in ('pulse_runs.csv','mhd_results.csv','simple_wave_runs.csv'):
        for row in csv.DictReader((HERE/name).open()):
            binaries[row['tag']]=row.get('binary_sha256','')
    for row in csv.DictReader((HERE/'production_smoke.csv').open()):
        binaries[f"production_{row['mode']}"]=row['binary_sha256']
    binaries['production_hlld']=json.loads(
        (HERE/'production_hlld_smoke.json').read_text())['binary_sha256']
    for row in csv.DictReader((HERE/'static_regression.csv').open()):
        binaries[f"static_{row['mode']}"]=row['binary_sha256']
    for row in csv.DictReader((HERE/'fourier_spectral_radius.csv').open()):
        for component in range(4):
            tag=(f"fourier_R{float(row['R0']):g}_u{float(row['velocity']):g}"
                 f"_N{row['n']}_k{row['wave']}_{row['mode']}_{component}"
                 f"_a{float(row['amp']):g}_dt{float(row['dt_scale']):g}"
                 f"_xo{row['xorder']}")
            binaries[tag]=row['binary_sha256']
    for row in csv.DictReader((HERE/'fourier_long_validation.csv').open()):
        binaries[f"fourier_long_R10_{row['mode']}"]=row['binary_sha256']
    ppm=next(r['binary_sha256'] for r in csv.DictReader(
        (HERE/'pulse_runs.csv').open()) if r['tag']=='uniform_N16_case0_rep20_xorder3')
    binaries['uniform_N16_case0_default_xorder3']=ppm
    rows=[]
    for folder in sorted(RAW.iterdir()):
        cmd=folder/'command.json';inp=folder/'input.in'
        if not cmd.exists() or not inp.exists():continue
        rows.append(dict(tag=folder.name,
            binary_sha256=binaries.get(folder.name,''),
            input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
            command=json.dumps(json.loads(cmd.read_text()),separators=(',',':')),
            raw_path=str(folder)))
    with gzip.open(HERE/'command_manifest.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for source,name in [
        ('uniform_N32_case0_rep1','input_pulse_uniform.in'),
        ('amr_N32_case0_rep1','input_pulse_amr.in'),
        ('mhd_B0.15_jump0.1_case0','input_shock_mhd.in')]:
        (HERE/name).write_bytes((RAW/source/'input.in').read_bytes())
    arrays={}
    metadata={}
    for tag in SELECTED:
        folder=RAW/tag
        files=sorted(folder.glob('*.volume.*.athdf')) if 'simple_wave' not in tag \
            else sorted(folder.glob('*.prim_x_slice.*.athdf'))
        if not files:raise FileNotFoundError(tag)
        for idx,path in enumerate((files[0],files[-1])):
            with h5py.File(path) as f:
                if f['prim'].dtype!=np.dtype('float64'):
                    raise ValueError(f'{tag}: selected fields require double HDF5')
                key=f'{tag}_{"initial" if idx==0 else "final"}'
                arrays[key]=f['prim'][:]
                metadata[key]=dict(time=float(f.attrs['Time']),
                    levels=f['Levels'][:].astype(int).tolist(),
                    logical_locations=f['LogicalLocations'][:].astype(int).tolist(),
                    root_grid_size=f.attrs['RootGridSize'].astype(int).tolist(),
                    dataset=str(path.relative_to(HERE)))
    np.savez_compressed(HERE/'selected_fields.npz',**arrays)
    (HERE/'selected_fields.json').write_text(json.dumps(metadata,indent=2)+'\n')
    saved=HERE/'sample_logs';saved.mkdir(exist_ok=True)
    for tag in LOGS:
        content=(RAW/tag/'run.log').read_bytes()
        with gzip.open(saved/f'{tag}.log.gz','wb',compresslevel=9) as out:
            out.write(content)
    print('manifest runs',len(rows),'selected fields',len(arrays))


if __name__=='__main__':main()
