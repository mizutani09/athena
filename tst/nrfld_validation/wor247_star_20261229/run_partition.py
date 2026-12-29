#!/usr/bin/env python3
"""One-rank versus two-rank HLLC contact control at fixed block layout."""
import csv
import json
import subprocess

import numpy as np

from run_variable import HERE, load


def main():
    rows = []
    for mode in ('C1', 'C2', 'C3'):
        original = HERE / 'raw' / f'contact_transition_N128_{mode}'
        folder = HERE / 'raw' / f'contact_transition_N128_{mode}_rank1'
        folder.mkdir(parents=True, exist_ok=True)
        command = json.loads((original / 'command.json').read_text())
        command[command.index('-np')+1] = '1'
        command[command.index('-d')+1] = str(folder)
        command = [item.replace(f'contact_transition_N128_{mode}',
            f'contact_transition_N128_{mode}_rank1') if item.startswith('job/problem_id=')
            else item for item in command]
        (folder / 'command.json').write_text(json.dumps(command, indent=2)+'\n')
        with (folder / 'run.log').open('w') as output:
            process = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
        assert process.returncode == 0
        x2, q2, t2 = load(sorted(original.glob('*.prim_x_slice.*.athdf'))[-1])
        x1, q1, t1 = load(sorted(folder.glob('*.prim_x_slice.*.athdf'))[-1])
        assert np.array_equal(x1,x2) and t1 == t2
        for field, i in (('rho',0),('pressure',1),('velocity',2),('Er',5)):
            difference = q1[i]-q2[i]
            rows.append(dict(mode=mode, field=field,
                linf=float(np.max(abs(difference))),
                l1=float(np.mean(abs(difference)))))
    with (HERE / 'partition_results.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('max rank difference', max(row['linf'] for row in rows))


if __name__ == '__main__':
    main()
