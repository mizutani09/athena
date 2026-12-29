#!/usr/bin/env python3
"""Four factorial WOR-244 cases on an oblique variable-limiter pulse."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CASES = {0: ('A', 'A'), 1: ('D', 'A'),
         2: ('A', 'C1'), 3: ('D', 'C1')}


def input_text(amr):
    base = (ROOT/'inputs/radiation/athinput.nrfld_advect_pulse').read_text()
    base = base.replace('<problem>', '<problem>\n'
        'wor247_variable_oblique_pulse = true\n'
        'wor247_planck_factor = 1\nwor247_pulse_fixed_dt = 0.00025\n'
        'wor244_b1 = 0\nwor244_b2 = 0\nwor244_b3 = 0')
    base = base.replace('<time>', '<output4>\nfile_type = hdf5\n'
        'id = volume\nvariable = prim\ndt = 0.005\n\n<time>')
    base = base.replace('<mesh>', '<mesh>\nrefinement = '
        + ('static' if amr else 'none'))
    base = base.replace('<fld>', '<fld>\n'
        'explicit_face_closure = A\n'
        'radiation_star_state = A\n'
        'radiation_star_diagnostics = true')
    if amr:
        base = base.replace('<hydro>', '<refinement1>\nlevel = 1\n'
            'x1min = -16\nx1max = 16\n'
            'x2min = -16\nx2max = 16\n'
            'x3min = -16\nx3max = 16\n\n<hydro>')
    return base


def run(n, case, amr, ranks, tlim, dt, repetition, block, b, xorder):
    closure, star = CASES[case]
    tag = ('amr' if amr else 'uniform') + f'_N{n}_case{case}_rep{repetition}'
    if block != 8:tag += f'_b{block}'
    if b:tag += f'_B{b:g}'
    if xorder != 2:tag += f'_xorder{xorder}'
    folder = HERE/'raw'/tag
    folder.mkdir(parents=True, exist_ok=True)
    inp = folder/'input.in'
    inp.write_text(input_text(amr))
    cmd = ['mpirun', '-np', str(ranks), str(ROOT/'bin/athena'),
           '-i', str(inp), '-d', str(folder),
           f'job/problem_id={tag}',
           f'mesh/nx1={n}', f'mesh/nx2={n}', f'mesh/nx3={n}',
           'mesh/x1min=-32', 'mesh/x1max=32',
           'mesh/x2min=-32', 'mesh/x2max=32',
           'mesh/x3min=-32', 'mesh/x3max=32',
           f'meshblock/nx1={block}', f'meshblock/nx2={block}',
           f'meshblock/nx3={block}',
           f'time/tlim={tlim}', 'time/nlim=1000', 'time/cfl_number=.03',
           f'time/xorder={xorder}',
           'output1/dcycle=1', f'output2/dt={tlim}',
           f'output3/dt={tlim}', f'output4/dt={tlim}',
           'problem/T0=1e7', 'problem/T1=1.2e7',
           'problem/rho0=1.2', 'problem/w=8', 'problem/v0=2e7',
           'problem/opacity_mass_coeff=.005',
           'problem/force_lambda_one_third=false',
           f'problem/wor244_b1={b}',f'problem/wor244_b2={b}',
           f'problem/wor244_b3={b/3}',
           'problem/wor247_planck_factor=1',
           f'problem/wor247_pulse_fixed_dt={dt}',
           'fld/fixed_flux_limiter=false', 'fld/cut_diff=false',
           'fld/radiation_star_diagnostics=true',
           f'fld/explicit_face_closure={closure}',
           f'fld/radiation_star_state={star}',
           'nrfld/smoothing_only=false',
           'nrfld/nr_threshold=1e-10',
           'nrfld/threshold=1e-10']
    (folder/'command.json').write_text(json.dumps(cmd, indent=2)+'\n')
    binary_sha = hashlib.sha256((ROOT/'bin/athena').read_bytes()).hexdigest()
    tic = time.perf_counter()
    with (folder/'run.log').open('w') as out:
        cp = subprocess.run(['/usr/bin/time', '-f', '%M', '-o',
            str(folder/'peak_rss_kb.txt'), *cmd], stdout=out,
            stderr=subprocess.STDOUT)
    wall = time.perf_counter()-tic
    log = (folder/'run.log').read_text()
    counts = [tuple(map(int, v)) for v in re.findall(
        r'attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)',
        log)]
    steps = re.findall(r'^cycle=(\d+) time=', log, re.M)
    success = cp.returncode == 0 and 'Terminating on time limit' in log \
        and 'FATAL ERROR' not in log
    return dict(tag=tag, n=n, case=case, rep=repetition, block=block, B=b,
        xorder=xorder,
        closure=closure, star=star,
        amr=int(amr), ranks=ranks, tlim=tlim, fixed_dt=dt,
        binary_sha256=binary_sha,
        input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
        success=int(success), returncode=cp.returncode, wall_s=wall,
        peak_process_rss_kb=int((folder/'peak_rss_kb.txt').read_text()),
        steps=int(steps[-1]) if steps else -1,
        star_attempts=sum(v[0] for v in counts),
        star_fallbacks=sum(sum(v[1:]) for v in counts))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=16)
    p.add_argument('--cases', type=int, nargs='+', default=[0,1,2,3])
    p.add_argument('--amr', action='store_true')
    p.add_argument('--ranks', type=int, default=2)
    p.add_argument('--tlim', type=float, default=.005)
    p.add_argument('--dt', type=float, default=.00025)
    p.add_argument('--rep', type=int, default=0)
    p.add_argument('--block', type=int, default=8)
    p.add_argument('--b', type=float, default=0.0)
    p.add_argument('--xorder', type=int, default=2)
    a=p.parse_args()
    out=HERE/'pulse_runs.csv'
    rows=list(csv.DictReader(out.open())) if out.exists() else []
    for case in a.cases:
        row=run(a.n,case,a.amr,a.ranks,a.tlim,a.dt,a.rep,a.block,a.b,a.xorder)
        rows=[old for old in rows if old['tag']!=row['tag']]+[row]
        with out.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
            w.writeheader();w.writerows(rows)
        print(row['tag'], 'success',row['success'],'steps',row['steps'],
              'wall',round(row['wall_s'],2),flush=True)
        if not row['success']:
            raise RuntimeError(f"run failed: {row['tag']}")


if __name__ == '__main__':
    main()
