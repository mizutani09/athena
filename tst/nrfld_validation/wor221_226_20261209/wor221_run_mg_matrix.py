#!/usr/bin/env python3
"""Run controlled diagnostic MG Richardson and production MG one-step cases."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--ranks', type=int, default=1)
    p.add_argument('--method', choices=('diagnostic', 'production', 'both'),
                   default='both')
    args = p.parse_args()
    binary = args.binary.resolve()
    methods = ('diagnostic', 'production') if args.method == 'both' else (args.method,)
    for input_path in sorted(args.inputs.glob('gaussian_*.input')):
        for method in methods:
            case = args.output / input_path.stem / method
            (case / 'output').mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.pop('ATHENA_WOR221_FULL_HISTORY_DIR', None)
            env.pop('ATHENA_WOR221_MG_DIAGNOSTIC', None)
            env.pop('ATHENA_WOR221_MG_DIAGNOSTIC_DIR', None)
            env.pop('ATHENA_WOR221_PRODUCTION_MG_HISTORY', None)
            source = input_path.read_text()
            if method == 'production':
                source = '\n'.join(line for line in source.splitlines()
                                   if not line.strip().startswith('linear_preconditioner')) + '\n'
                options = ['nrfld/linear_solver=mg']
                env['ATHENA_WOR221_PRODUCTION_MG_HISTORY'] = '1'
            else:
                options = ['nrfld/linear_solver=fgmres',
                           'nrfld/linear_preconditioner=mg_vcycle']
                env['ATHENA_WOR221_MG_DIAGNOSTIC'] = '1'
                (case / 'history').mkdir(exist_ok=True)
                env['ATHENA_WOR221_MG_DIAGNOSTIC_DIR'] = str((case / 'history').resolve())
            (case / 'input.used').write_text(source)
            (case / 'options.txt').write_text('\n'.join(options) + '\n')
            (case / 'provenance.txt').write_text(
                'publication_source_commit=54494e9ee31c8abf87e2a7b9429748516383dd5d\n'
                'publication_src_tree=62db17d416cd7f2e733b134d95f939a7c33746cf\n'
                f'diagnostic_binary_sha256={digest(binary)}\n'
                f'input_sha256={digest(case / "input.used")}\n'
                f'ranks={args.ranks}\n')
            cmd = ['/usr/bin/time', '-v', '-o', 'resources.txt', 'mpirun',
                   '-np', str(args.ranks), str(binary), '-i', 'input.used',
                   '-d', 'output', *options]
            with (case / 'stdout.log').open('w') as stdout, \
                 (case / 'stderr.log').open('w') as stderr:
                run = subprocess.run(cmd, cwd=case, env=env,
                                     stdout=stdout, stderr=stderr, check=False)
            (case / 'exit_code.txt').write_text(f'{run.returncode}\n')
            print(input_path.stem, method, run.returncode, flush=True)


if __name__ == '__main__':
    main()
