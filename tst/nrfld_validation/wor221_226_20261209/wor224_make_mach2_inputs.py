#!/usr/bin/env python3
"""Create face-aligned, cubic-cell Mach-2 PLM/PPM comparison inputs."""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from wor224_make_pulse_inputs import replace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--n',type=int,nargs='+',default=[128,256])
    p.add_argument('--pilot-steps',type=int,default=10)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    # x=1.953125 is a cell face for both Nx=256 and 512; for Nx=128 it
    # lies inside a cell, so the Nx=128 case is a health pilot only.
    for n in a.n:
        if n%8:raise ValueError('Nx must be a multiple of 8')
        dx=1500/n
        for name,order in [('plm',2),('ppm',3)]:
            label=f'n{n}_{name}'
            text=a.source.read_text()
            if a.pilot_steps:
                for section in ('output2','output3'):
                    text=text.replace(f'<{section}>\n',
                                      f'<{section}>\ndcycle = {a.pilot_steps}\n',1)
            changes=[('job','problem_id',f'wor224_mach2_{label}'),
                     ('time','xorder',order),('time','nlim',a.pilot_steps if a.pilot_steps else -1),
                     ('mesh','nx1',n),('mesh','nx2',8),('mesh','nx3',8),
                     ('mesh','x2min',-4*dx),('mesh','x2max',4*dx),
                     ('mesh','x3min',-4*dx),('mesh','x3max',4*dx),
                     ('meshblock','nx1',8),('meshblock','nx2',8),('meshblock','nx3',8),
                     ('problem','x_discont',1.953125)]
            if a.pilot_steps:
                changes.extend([('output2','dt',-1),('output3','dt',-1),
                                ('output2','dcycle',a.pilot_steps),
                                ('output3','dcycle',a.pilot_steps)])
            else:
                changes.extend([('output2','dt',0.05),('output3','dt',0.05)])
            for section,key,value in changes:
                text=replace(text,section,key,value)
            path=a.out/f'wor224_mach2_{label}.input'
            path.write_text(text)
            print(path,hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':main()
