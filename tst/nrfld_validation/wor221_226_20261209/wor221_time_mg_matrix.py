#!/usr/bin/env python3
"""Five-launch local timing control for the four solver paths on six meshes."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time


METHODS = ('fgmres_none', 'fgmres_mg', 'diagnostic_mg', 'production_mg')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fields(line):
    return dict(re.findall(r'(\w+)=([^\s]+)', line))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--repeats', type=int, default=5)
    args = p.parse_args()
    binary = args.binary.resolve()
    rows = []
    for input_path in sorted(args.inputs.glob('gaussian_*.input')):
        for method in METHODS:
            for launch in range(1, args.repeats + 1):
                case = args.output / input_path.stem / method / f'launch_{launch:02d}'
                (case / 'output').mkdir(parents=True, exist_ok=True)
                source = input_path.read_text()
                env = os.environ.copy()
                for name in ('ATHENA_WOR221_FULL_HISTORY_DIR',
                             'ATHENA_WOR221_MG_DIAGNOSTIC_DIR',
                             'ATHENA_WOR221_MG_DIAGNOSTIC',
                             'ATHENA_WOR221_PRODUCTION_MG_HISTORY',
                             'ATHENA_WOR221_PRODUCTION_MG_CLOCK'):
                    env.pop(name, None)
                if method == 'production_mg':
                    source = '\n'.join(line for line in source.splitlines()
                                       if not line.strip().startswith('linear_preconditioner')) + '\n'
                    options = ['nrfld/linear_solver=mg']
                    env['ATHENA_WOR221_PRODUCTION_MG_CLOCK'] = '1'
                else:
                    options = ['nrfld/linear_solver=fgmres',
                               'nrfld/linear_preconditioner=none'
                               if method == 'fgmres_none' else
                               'nrfld/linear_preconditioner=mg_vcycle']
                    if method == 'diagnostic_mg':
                        env['ATHENA_WOR221_MG_DIAGNOSTIC'] = '1'
                (case / 'input.used').write_text(source)
                (case / 'options.txt').write_text('\n'.join(options) + '\n')
                (case / 'provenance.txt').write_text(
                    'publication_source_commit=54494e9ee31c8abf87e2a7b9429748516383dd5d\n'
                    'publication_src_tree=62db17d416cd7f2e733b134d95f939a7c33746cf\n'
                    f'diagnostic_binary_sha256={digest(binary)}\n'
                    f'input_sha256={digest(case / "input.used")}\n'
                    'ranks=1\n')
                command = ['/usr/bin/time', '-v', '-o', 'resources.txt', 'mpirun',
                           '-np', '1', str(binary), '-i', 'input.used', '-d', 'output',
                           *options]
                start = time.perf_counter()
                with (case / 'stdout.log').open('w') as stdout, \
                     (case / 'stderr.log').open('w') as stderr:
                    run = subprocess.run(command, cwd=case, env=env,
                                         stdout=stdout, stderr=stderr, check=False)
                wall = time.perf_counter() - start
                log = (case / 'stdout.log').read_text()
                resources = (case / 'resources.txt').read_text()
                rss_match = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)',
                                      resources)
                rss = int(rss_match.group(1)) if rss_match else None
                if method.startswith('fgmres_'):
                    hit = next((line for line in log.splitlines()
                                if line.startswith('[LINEAR_FGMRES]')), None)
                    val = fields(hit) if hit else {}
                    iteration = int(val['iterations']) if val else None
                    true = float(val['relative_residual']) if val else None
                    first_linear_wall = float(val['linear_wall_seconds']) if val else None
                    mg_cycles = iteration if method == 'fgmres_mg' else 0
                    matvec = iteration + (iteration + 19)//20 if iteration else None
                elif method == 'diagnostic_mg':
                    hit = next((line for line in log.splitlines()
                                if line.startswith('[WOR221_MG_RICHARDSON_FINAL]')), None)
                    val = fields(hit) if hit else {}
                    iteration = int(val['iterations']) if val else None
                    true = float(val['true']) if val else None
                    first_linear_wall = float(val['wall_sec']) if val else None
                    mg_cycles = int(val['mg_vcycles']) if val else None
                    matvec = int(val['operator_applications']) if val else None
                else:
                    hits = [fields(line) for line in log.splitlines()
                            if line.startswith('[WOR221_PRODUCTION_MG_CLOCK]')]
                    iteration, true, mg_cycles, matvec = None, None, None, None
                    first_linear_wall = float(hits[0]['wall_sec']) if hits else None
                nr = re.findall(r'\[NR\] status=converged iterations=(\d+)', log)
                success = run.returncode == 0 and len(nr) == 1 and \
                    'Terminating on cycle limit' in log
                rows.append(dict(case=input_path.stem, method=method, launch=launch,
                                 success=int(success), returncode=run.returncode,
                                 iterations_first_solve=iteration,
                                 true_residual_first_solve=true,
                                 operator_applications_first_solve=matvec,
                                 mg_vcycles_first_solve=mg_cycles,
                                 linear_wall_first_solve=first_linear_wall,
                                 newton_iterations=int(nr[0]) if nr else None,
                                 process_wall=wall, peak_rss_kib=rss))
                print(input_path.stem, method, launch, 'PASS' if success else 'FAIL',
                      flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'timing_launches.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
