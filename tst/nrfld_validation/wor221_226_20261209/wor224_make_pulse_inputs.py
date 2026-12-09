#!/usr/bin/env python3
"""Make matched PLM/PPM pulse inputs from the accepted WOR-211 input."""
import argparse
import hashlib
import re
from pathlib import Path


def replace(text, section, key, value):
    pattern = rf'(?ms)(^<{section}>\s*\n)(.*?)(?=^<|\Z)'
    match = re.search(pattern, text)
    if match is None:
        raise ValueError(f'missing section {section}')
    body = match.group(2)
    line = rf'(?m)^({re.escape(key)}\s*=\s*)[^\n]*(?:\n|$)'
    if re.search(line, body) is None:
        raise ValueError(f'missing {section}/{key}')
    body = re.sub(line, lambda m: f'{m.group(1)}{value}\n', body, count=1)
    return text[:match.start(2)] + body + text[match.end(2):]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('static_input', type=Path)
    p.add_argument('moving_input', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--nx', type=int, default=256)
    p.add_argument('--nlim', type=int, default=100)
    p.add_argument('--final-output', action='store_true',
                   help='keep the accepted physical-time output schedule')
    a = p.parse_args()
    if a.nx % 8 or a.nx < 64:
        raise ValueError('nx must be divisible by 8 and >= 64')
    a.output.mkdir(parents=True, exist_ok=True)
    dx = 1024 / a.nx
    transverse_half = 4*dx
    for frame, source in [('static', a.static_input), ('moving', a.moving_input)]:
        original = source.read_text()
        for order, xorder in [('plm', 2), ('ppm', 3)]:
            text = original
            changes = [
                ('job','problem_id',f'wor224_pulse_{frame}_{order}'),
                ('time','xorder',xorder),
                ('time','nlim',a.nlim),
                ('mesh','nx1',a.nx),
                ('mesh','nx2',8),
                ('mesh','nx3',8),
                ('mesh','x2min',-transverse_half),
                ('mesh','x2max',transverse_half),
                ('mesh','x3min',-transverse_half),
                ('mesh','x3max',transverse_half),
                ('meshblock','nx1',8),
                ('meshblock','nx2',8),
                ('meshblock','nx3',8),
            ]
            if not a.final_output:
                changes.extend([('output2','dcycle',a.nlim),
                                ('output3','dcycle',a.nlim)])
            for section,key,value in changes:
                text = replace(text,section,key,value)
            if not a.final_output:
                for section in ('output2','output3'):
                    text = replace(text,section,'dt',-1)
            path = a.output/f'wor224_pulse_{frame}_{order}.input'
            path.write_text(text)
            print(path,hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
