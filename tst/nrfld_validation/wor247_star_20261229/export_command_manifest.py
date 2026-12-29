#!/usr/bin/env python3
"""Archive exact launch arguments and input hashes without large HDF5 files."""
import csv
import gzip
import hashlib
import json

from run_fixed import HERE


def main():
    rows = []
    for path in sorted((HERE / 'raw').glob('*/command.json')):
        command = json.loads(path.read_text())
        input_arg = command[command.index('-i')+1]
        input_path = path.parent / 'input.in'
        if not input_path.exists():
            input_path = HERE / 'input_fixed.in'
        rows.append(dict(run=str(path.parent.relative_to(HERE)),
            command_json=json.dumps(command, separators=(',', ':')),
            input_path=input_arg,
            input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
            run_log_sha256=hashlib.sha256((path.parent/'run.log').read_bytes()).hexdigest()
                if (path.parent/'run.log').exists() else ''))
    with gzip.open(HERE / 'command_manifest.csv.gz', 'wt', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'commands')


if __name__ == '__main__':
    main()
