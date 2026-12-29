#!/usr/bin/env python3
"""Short HLLD-FLD run of the production-only candidate (B=0 path)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import h5py

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('candidate_root',type=Path)
    root=p.parse_args().candidate_root.resolve()
    folder=HERE/'raw'/'production_hlld'
    folder.mkdir(parents=True,exist_ok=True)
    source=(root/'inputs/radiation/athinput.nrfld_shock_tube').read_text()
    source=source.replace('<fld>','<fld>\nexplicit_face_closure = D\n'
                  'radiation_star_state = C1')
    inp=folder/'input.in';inp.write_text(source)
    cmd=['mpirun','-np','2',str(root/'bin/athena'),'-i',str(inp),
         '-d',str(folder),'job/problem_id=wor244_production_hlld',
         'mesh/nx1=64','mesh/nx2=4','mesh/nx3=4',
         'mesh/x2max=.0625','mesh/x3max=.0625',
         'meshblock/nx1=4','meshblock/nx2=4','meshblock/nx3=4',
         'time/nlim=1','time/tlim=.001','time/cfl_number=.005',
         'output2/x2_slice=.03125','output2/x3_slice=.03125',
         'output3/x2_slice=.03125','output3/x3_slice=.03125',
         'output2/dt=1e-5','output3/dt=1e-5',
         'fld/const_opacity_P=1e-20','fld/const_opacity_R=.01']
    (folder/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
    with (folder/'run.log').open('w') as out:
        cp=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
    log=(folder/'run.log').read_text()
    paths=sorted(folder.glob('*.prim_x_slice.*.athdf'))
    ok=cp.returncode==0 and 'FATAL ERROR' not in log and len(paths)>1
    result=dict(success=ok,returncode=cp.returncode,
        binary_sha256=hashlib.sha256((root/'bin/athena').read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest())
    if ok:
        with h5py.File(paths[-1]) as f:
            q=f['prim'][:]
            result.update(min_rho=float(q[0].min()),
                          min_pressure=float(q[1].min()),
                          min_Er=float(q[5].min()))
    (HERE/'production_hlld_smoke.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
    if not ok:raise RuntimeError(log[-800:])


if __name__=='__main__':main()
