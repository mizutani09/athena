#!/usr/bin/env python3
"""Fixed-lambda nonlinear simple-wave regression for cases 0-3."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from run_pulse_cases import ROOT,HERE,CASES

source=(HERE/'input_fixed.in').read_text()
source=source.replace('wor247_linear = true','wor247_linear = false')
source=source.replace('<problem>','<problem>\nwor239_acoustic = false\n'
    'wor239_nonlinear_simple_wave = true')


def run(n,case):
    closure,star=CASES[case]
    tag=f'simple_wave_N{n}_case{case}'
    folder=HERE/'raw'/tag;folder.mkdir(parents=True,exist_ok=True)
    inp=folder/'input.in';inp.write_text(source)
    width=4/n
    cmd=['mpirun','-np','2',str(ROOT/'bin/athena'),'-i',str(inp),'-d',str(folder),
         f'job/problem_id={tag}',f'mesh/nx1={n}',
         'mesh/nx2=4','mesh/nx3=4','meshblock/nx1=4',
         'meshblock/nx2=4','meshblock/nx3=4',
         'mesh/x2min=0',f'mesh/x2max={width}',
         'mesh/x3min=0',f'mesh/x3max={width}',
         f'output2/x2_slice={width/2}',f'output2/x3_slice={width/2}',
         f'output3/x2_slice={width/2}',f'output3/x3_slice={width/2}',
         'output2/dcycle=100000','output3/dcycle=100000',
         'time/nlim=100000','time/tlim=.1','time/cfl_number=.08',
         'problem/rho0=1','problem/p0=.6','problem/wor239_erad0=2',
         'problem/amp=.5','problem/num_wave=1',
         'problem/kappa_P=0','problem/kappa_R=1e20',
         'problem/wor247_fixed_dt=-1',
         'fld/wor244_fixed_r0=-1',
         f'fld/explicit_face_closure={closure}',
         f'fld/radiation_star_state={star}']
    (folder/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
    tic=time.perf_counter()
    with (folder/'run.log').open('w') as out:
        cp=subprocess.run(['/usr/bin/time','-f','%M','-o',
            str(folder/'peak_rss_kb.txt'),*cmd],stdout=out,
            stderr=subprocess.STDOUT)
    log=(folder/'run.log').read_text()
    success=cp.returncode==0 and 'Terminating on time limit' in log \
        and 'FATAL ERROR' not in log
    counts=[tuple(map(int,v)) for v in re.findall(
        r'attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)',log)]
    steps=re.findall(r'^cycle=(\d+) time=',log,re.M)
    return dict(tag=tag,n=n,case=case,closure=closure,star=star,
        success=int(success),steps=int(steps[-1]) if steps else -1,
        wall_s=time.perf_counter()-tic,
        peak_process_rss_kb=int((folder/'peak_rss_kb.txt').read_text()),
        binary_sha256=hashlib.sha256((ROOT/'bin/athena').read_bytes()).hexdigest(),
        star_attempts=sum(v[0] for v in counts),
        star_fallbacks=sum(sum(v[1:]) for v in counts))


def main():
    rows=[]
    for n in (64,128,256):
        for case in CASES:
            row=run(n,case);rows.append(row)
            with (HERE/'simple_wave_runs.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                w.writeheader();w.writerows(rows)
            print(row['tag'],row['success'],row['steps'],
                  round(row['wall_s'],2),flush=True)
            if not row['success']:raise RuntimeError(row['tag'])


if __name__=='__main__':main()
