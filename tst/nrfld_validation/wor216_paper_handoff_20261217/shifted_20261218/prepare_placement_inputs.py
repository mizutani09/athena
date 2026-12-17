#!/usr/bin/env python3
"""Change only fixed-SMR coverage or block size for existing shifted pulses."""
from pathlib import Path

ROOT=Path('/mnt/d/output/simulation/wor216_shifted_root_cause_20261218')
BASE=Path('/mnt/d/output/simulation/wor216_shifted_pulse_20261218/inputs')
CASES=('s32','s64')
POSITIONS=('face','coarse','diagonal','corner')

def set_section(text,section,key,value):
    lines=text.splitlines()
    begin=lines.index(f'<{section}>')
    end=next((i for i in range(begin+1,len(lines)) if lines[i].startswith('<')),len(lines))
    indexes=[i for i in range(begin+1,end) if lines[i].split('=')[0].strip()==key]
    assert len(indexes)==1,(section,key,indexes)
    lines[indexes[0]]=f'{key} = {value}'
    return '\n'.join(lines)+'\n'

def main():
    out=ROOT/'inputs';out.mkdir(parents=True,exist_ok=True)
    for pos in POSITIONS:
        for case in CASES:
            base=(BASE/f'{pos}_{case}.in').read_text()
            if pos=='diagonal':
                block=4 if case=='s32' else 8
                for axis in ('nx1','nx2','nx3'):
                    base=set_section(base,'meshblock',axis,block)
                region=((.125,.625),(.375,.875),(.125,.625))
            elif pos=='corner':
                region=((0.,.5),(0.,.5),(0.,.5))
            else:
                region=((0.,.5),(.25,.75),(.25,.75))
            # Paired control, including matching MeshBlock size for diagonal.
            baseline=base.replace(f'problem_id = shifted_{pos}_{case}',
                                  f'problem_id = placement_{pos}_{case}_control')
            (out/f'{pos}_{case}_control.in').write_text(baseline)
            moved=base.replace(f'problem_id = shifted_{pos}_{case}',
                               f'problem_id = placement_{pos}_{case}_moved')
            for axis,limits in enumerate(region,1):
                for side,value in zip(('min','max'),limits):
                    moved=set_section(moved,'refinement1',f'x{axis}{side}',value)
            (out/f'{pos}_{case}_moved.in').write_text(moved)

if __name__=='__main__':main()
