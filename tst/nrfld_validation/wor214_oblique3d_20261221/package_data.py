#!/usr/bin/env python3
"""Pack completed-run compact analysis inputs beside the figures."""
import argparse,csv,hashlib,shutil,tarfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
FILES=('setup.json','input','fourier_timeseries.csv','profile_initial.csv',
       'profile_final.csv','profiles_metadata.json','manifest.sha256',
       'initial_hdf.sha256','final_hdf.sha256','slurm_job.txt',
       'resources.txt','complete.txt')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'results')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for name in ('summary.csv','mode_purity.csv'):
        shutil.copy2(a.root/name,a.out/name)
        dest=a.out/name
        dest.write_bytes(dest.read_bytes().replace(b'\r\n',b'\n'))
    runs=[r['run'] for r in csv.DictReader((a.root/'summary.csv').open())]
    dest=a.out/'compact_analysis_data.tar.gz'
    with tarfile.open(dest,'w:gz') as tar:
        for name in ('summary.csv','mode_purity.csv'):
            tar.add(a.root/name,arcname=name)
        for run in runs:
            for name in FILES:
                f=a.root/run/name
                if f.exists():tar.add(f,arcname=f'{run}/{name}')
    digest=hashlib.sha256(dest.read_bytes()).hexdigest()
    (a.out/'compact_analysis_data.sha256').write_text(
        f'{digest}  {dest.name}\n')
    print(len(runs),'runs',dest, dest.stat().st_size,'bytes',digest)

if __name__=='__main__':main()
