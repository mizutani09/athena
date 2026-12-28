#!/usr/bin/env python3
"""Summarize solver convergence and star fallback from archived XD logs."""
import argparse
import csv
import re
import tarfile
from pathlib import Path


def summarize(archive, prefix, case, ns):
    rows = []
    with tarfile.open(archive) as tar:
        for n in ns:
            for mode in 'BC':
                folder = prefix(n)
                name = f'{folder}/n{n}_{mode}/run.log'
                log = tar.extractfile(name).read().decode()
                assert f'[WOR239_STAR_CONFIG] mode={mode} ' in log
                assert 'Terminating on time limit' in log and 'FATAL ERROR' not in log
                cycles = re.findall(r'time=[^ ]+ cycle=(\d+)', log)
                nr = [int(x) for x in re.findall(
                    r'\[NR\] status=(?:converged|accepted_backward_retry) iterations=(\d+)',
                    log)]
                linear = [int(x) for x in re.findall(
                    r'\[LINEAR_FGMRES\] iterations=(\d+)', log)]
                counts = [tuple(map(int, match)) for match in re.findall(
                    r'\[WOR239_STAR_COUNTS\] rank=\d+ gid=\d+ attempts=(\d+) '
                    r'invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)', log)]
                assert len(cycles) == 1 and counts
                rows.append(dict(case=case, n=n, mode=mode, cycles=int(cycles[0]),
                                 newton_max=max(nr) if nr else -1,
                                 linear_max=max(linear) if linear else -1,
                                 backward_retries=log.count('[NR_BACKWARD_RETRY]'),
                                 star_attempts=sum(x[0] for x in counts),
                                 star_fallbacks=sum(sum(x[1:]) for x in counts)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ordinary', type=Path, required=True)
    parser.add_argument('--contrast', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.ordinary,
                     lambda n: 'ref_376165' if n == 2048 else 'ref_376164',
                     'ordinary', (512, 1024, 2048))
    rows += summarize(args.contrast,
                      lambda n: 'contrast_high_2048' if n == 2048 else 'contrast_376173',
                      'rho_ratio_1000', (256, 512, 1024, 2048))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
