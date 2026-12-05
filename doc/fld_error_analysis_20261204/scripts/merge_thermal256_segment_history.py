#!/usr/bin/env python3
"""Join the two restarted N256 thermal-wave history files in time order."""

import argparse
from pathlib import Path


def rows(path):
    return [line for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith('#')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    first_text = args.first.read_text().splitlines()
    headers = [line for line in first_text if line.startswith('#')]
    assert len(headers) >= 2 and '[1]=time' in headers[1]
    data = rows(args.first) + rows(args.second)
    times = [float(line.split()[0]) for line in data]
    # The restart path takes one additional ~1e-22 s step to hit tlim exactly.
    assert len(data) == 102, len(data)
    assert all(b > a for a, b in zip(times, times[1:]))
    assert abs(times[0]) < 1e-20 and abs(times[-1] - 1e-7) < 1e-15
    args.output.write_text('\n'.join(headers[:2] + data) + '\n')


if __name__ == '__main__':
    main()
