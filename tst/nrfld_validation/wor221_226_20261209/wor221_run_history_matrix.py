#!/usr/bin/env python3
"""Run one-step, first-Schur FGMRES history controls on a disposable binary."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('inputs', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--ranks', type=int, default=1)
    p.add_argument('--select', nargs='*', default=[])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    binary = a.binary.resolve()
    for source in sorted(a.inputs.glob('gaussian_*.input')):
        if a.select and not any(token in source.stem for token in a.select):
            continue
        for method in ('reference', 'none', 'mg'):
            case = a.out / source.stem / method
            (case / 'output').mkdir(parents=True, exist_ok=True)
            if method != 'reference':
                (case / 'history').mkdir(exist_ok=True)
            shutil.copy2(source, case / 'input.used')
            options = ['nrfld/linear_preconditioner=' +
                       ('mg_vcycle' if method == 'mg' else 'none'),
                       'nrfld/fgmres_threshold=' +
                       ('1e-13' if method == 'reference' else '1e-10'),
                       'nrfld/fgmres_restart=' +
                       ('64' if method == 'reference' else '20')]
            (case / 'options.txt').write_text('\n'.join(options) + '\n')
            (case / 'provenance.txt').write_text(
                f'publication_source_commit=54494e9ee31c8abf87e2a7b9429748516383dd5d\n'
                f'publication_src_tree=62db17d416cd7f2e733b134d95f939a7c33746cf\n'
                f'diagnostic_binary_sha256={sha256(binary)}\n'
                f'input_sha256={sha256(case / "input.used")}\n'
                f'ranks={a.ranks}\n')
            env = os.environ.copy()
            env.pop('ATHENA_WOR221_FULL_HISTORY_DIR', None)
            if method != 'reference':
                env['ATHENA_WOR221_FULL_HISTORY_DIR'] = str((case / 'history').resolve())
            command = ['/usr/bin/time', '-v', '-o', 'resources.txt', 'mpirun',
                       '-np', str(a.ranks), str(binary), '-i', 'input.used',
                       '-d', 'output', *options]
            with (case / 'stdout.log').open('w') as stdout, \
                    (case / 'stderr.log').open('w') as stderr:
                result = subprocess.run(command, cwd=case, env=env,
                                        stdout=stdout, stderr=stderr, check=False)
            (case / 'exit_code.txt').write_text(str(result.returncode) + '\n')
            print(source.stem, method, result.returncode, flush=True)


if __name__ == '__main__':
    main()
