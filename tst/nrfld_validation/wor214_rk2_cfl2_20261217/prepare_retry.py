#!/usr/bin/env python3
"""Preserve nlim=100000 failed run and prepare identical N512 slow with higher nlim."""
import json
from pathlib import Path

ROOT=Path('/home/kosuke/simulation/wor214_rk2_cfl2_runs_20261217')
NAME='strong_slow_n512_a1e-05_dt0.00025_cfl0.025'
old=ROOT/NAME
failed=ROOT.parent/'wor214_rk2_cfl2_failed_20261217'/f'{NAME}_nlim100000'
assert old.exists() and not failed.exists()
failed.parent.mkdir(parents=True,exist_ok=True)
old.rename(failed)
old.mkdir()
text=(failed/'input').read_text()
assert text.count('nlim = 100000')==1
(old/'input').write_text(text.replace('nlim = 100000','nlim = 200000'))
setup=json.loads((failed/'setup.json').read_text())
setup['nlim_override']=200000
setup['failed_parent_run']=str(failed)
(old/'setup.json').write_text(json.dumps(setup,indent=2)+'\n')
print('Preserved failed run:',failed,'and prepared retry:',old)
