#!/usr/bin/env bash
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor214_obl3d_reduce
#SBATCH --output=/work/mizutaniks/wor214_oblique3d_20261221/postprocess_%j.out
set -euo pipefail
root=/work/mizutaniks/wor214_oblique3d_20261221
cd "$root"
python3 analyze.py runs >analyze_extended.log 2>&1
python3 - <<'PY'
import csv,tarfile
from pathlib import Path
root=Path('/work/mizutaniks/wor214_oblique3d_20261221')
runs=root/'runs'
rows=list(csv.DictReader((runs/'summary.csv').open()))
extended=[r for r in rows if int(r['n'])>=768 and r['mode'] in ('fast','slow')]
with (root/'extended_completed.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(extended)
with tarfile.open(root/'extended_compact.tgz','w:gz') as tar:
    for name in ('extended_completed.csv','analyze_extended.log'):
        tar.add(root/name,arcname=name)
    for row in extended:
        d=runs/row['run']
        for name in ('input','setup.json','narechania_oblique3d.hst',
                     'fourier_timeseries.csv','manifest.sha256','complete.txt',
                     'slurm_job.txt','resources.txt','initial_hdf.sha256',
                     'final_hdf.sha256'):
            p=d/name
            if p.exists():tar.add(p,arcname=f'runs/{d.name}/{name}')
print('extended completed',len(extended),'of 18 planned')
PY
sha256sum extended_compact.tgz >extended_compact.sha256
date -Ins >postprocess_complete.txt
