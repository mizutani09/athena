#!/usr/bin/env python3
"""Make paired HD/FLD inputs from the validated one-node diagnostic setup."""
from pathlib import Path
import hashlib
import re

here=Path(__file__).resolve().parent
source=here.parent/'crosscode_matched_weak_20261225/generated/inputs/long_n1'
out=here/'inputs'
out.mkdir(exist_ok=True)


def save(code,mode,text):
    path=out/f'{code}_{mode}.input'
    path.write_text(text)
    print(path.name,hashlib.sha256(path.read_bytes()).hexdigest())


ramses=(source/'ramses/input.nml').read_text()
assert ramses.count('nstepmax=91')==1 and ramses.count('fld=.true.')==1
for mode,flag in [('fld','.true.'),('hd','.false.')]:
    save('ramses',mode,ramses.replace('nstepmax=91','nstepmax=11').replace('fld=.true.',f'fld={flag}'))

castro=(source/'castro/inputs').read_text()
assert castro.count('max_step  = 91')==1 and castro.count('castro.do_radiation   = 1')==1
for mode,flag in [('fld','1'),('hd','0')]:
    save('castro',mode,castro.replace('max_step  = 91','max_step  = 11').replace('castro.do_radiation   = 1',f'castro.do_radiation   = {flag}'))

amrvac=(source/'amrvac/input.par').read_text()
assert amrvac.count('it_max = 91')==1 and amrvac.count('time_integrator = \'IMEX_ARS3\'')==1
amrvac=amrvac.replace('it_max = 91','it_max = 11').replace('time_max = 9.10000000000000045d-03','time_max = 1.10000000000000007d-03')
save('amrvac','fld',amrvac)
start=amrvac.index(' &rhd_list')
end=amrvac.index(' &fld_list',start)
close=re.search(r'(?m)^\s*/\s*$',amrvac[end:])
assert close is not None
fld_end=end+close.end()
hd=(amrvac[:start]+" &hd_list\n  hd_energy = .true.\n  hd_gamma = 1.6666666666666667d0\n /\n"+amrvac[fld_end:])
hd=hd.replace("   time_integrator = 'IMEX_ARS3'\n",'')
hd=hd.replace("6*'periodic'","5*'periodic'")
save('amrvac','hd',hd)

for mode,source_name in [('hd',here.parent/'athinput.weak64'),('fld',here.parent/'paper_port_20261224/athinput.hd_fld_weak64')]:
    athena=source_name.read_text()
    assert athena.count('nlim = 31')==1
    athena=athena.replace('nlim = 31','nlim = 11')
    for axis in (1,2,3):
        athena=athena.replace(f'nx{axis} = 64',f'nx{axis} = 256',1)
        athena=athena.replace(f'x{axis}max = 1.0',f'x{axis}max = 4.0',1)
    save('athena',mode,athena)
