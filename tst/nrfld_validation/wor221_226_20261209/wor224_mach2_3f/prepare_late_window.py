#!/usr/bin/env python3
"""Stage identical-physics Mach-2 final restarts for a fixed late-time window."""
from pathlib import Path
import hashlib
import re
import shutil

ROOT = Path('/home/kosuke/simulation')
OUT = ROOT / 'wor224_mach2_late_20261210' / 'stage'
CASES = {
    'n256_x2': ROOT / 'wor224_mach2_2vs3f_runs_20261210/n256_xorder2',
    'n256_x3': ROOT / 'wor224_mach2_3f_runs_20261210/control_n256_retry1',
    'n256_x3f': ROOT / 'wor224_mach2_3f_runs_20261210/full_n256',
    'n512_x2': ROOT / 'wor224_mach2_2vs3f_runs_20261210/n512_xorder2',
    'n512_x3': ROOT / 'wor224_mach2_3f_runs_20261210/control_n512',
    'n512_x3f': ROOT / 'wor224_mach2_3f_runs_20261210/full_n512',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_one(s, pattern, value):
    out, n = re.subn(pattern, value, s, count=1, flags=re.M)
    assert n == 1, (pattern, n)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, old in CASES.items():
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        original = old / 'input.used'
        source_rst, = (old / 'output').glob('*.final.rst')
        new_rst = dest / 'start_0p05.rst'
        shutil.copy2(source_rst, new_rst)
        s = original.read_text()
        s = replace_one(s, r'^problem_id\s*=.*$', f'problem_id = wor224_late_{name}')
        s = replace_one(s, r'^tlim\s*=.*$', 'tlim = 0.06')
        s = replace_one(s, r'^ncycle_out\s*=.*$', 'ncycle_out = 1000')
        # The restart supplies the state, and the input overrides only output cadence.
        # ForwardNextTime() advances a restart next_time by one new output dt.
        # Thus 0.050 schedules the first new output at 0.055 s.
        s = re.sub(r'(?m)^dt\s*=\s*0\.05\s*$', 'dt = 0.005\nnext_time = 0.050', s)
        assert s.count('next_time = 0.050') == 2
        (dest / 'input.used').write_text(s)
        (dest / 'original_input.sha256').write_text(f'{sha(original)}  {original}\n')
        (dest / 'original_restart.sha256').write_text(f'{sha(source_rst)}  {source_rst}\n')
        (dest / 'staged_restart.sha256').write_text(f'{sha(new_rst)}  start_0p05.rst\n')


if __name__ == '__main__':
    main()
