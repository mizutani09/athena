#!/usr/bin/env python3
"""Long diagnostic cohort with Athena++'s existing per-rank wall timer."""
from pathlib import Path
from prepare_placement_inputs import set_section

ROOT=Path('/mnt/d/output/simulation/wor216_shifted_root_cause_20261218')
BASE=Path('/mnt/d/output/simulation/wor216_shifted_pulse_20261218/inputs')

def main():
    dest=ROOT/'profile_inputs';dest.mkdir(parents=True,exist_ok=True)
    for pos in ('center','diagonal'):
        for grid in ('s32','s64'):
            text=(BASE/f'{pos}_{grid}.in').read_text()
            text=set_section(text,'time','tlim',0.03)
            text=text.replace(f'problem_id = shifted_{pos}_{grid}',
                              f'problem_id = profile_{pos}_{grid}')
            text+='\n<performance>\nenabled = true\nwarmup = 5\n'
            (dest/f'{pos}_{grid}.in').write_text(text)

if __name__=='__main__':main()
