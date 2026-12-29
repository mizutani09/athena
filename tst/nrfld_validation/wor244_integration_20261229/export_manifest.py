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


def main():
    binaries={}
    for name in ('pulse_runs.csv','mhd_results.csv','simple_wave_runs.csv'):
        for row in csv.DictReader((HERE/name).open()):
            binaries[row['tag']]=row.get('binary_sha256','')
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
    print('manifest runs',len(rows),'selected fields',len(arrays))


if __name__=='__main__':main()
