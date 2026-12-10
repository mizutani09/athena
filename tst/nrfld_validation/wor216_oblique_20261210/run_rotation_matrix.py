#!/usr/bin/env python3
"""Launch the local N=32 rotation matrix without overwriting prior runs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
from run_rotation import run_name


def modes(scope, family):
    """Signed planar modes or 3-D modes with two transverse gradients."""
    if family=="volume":
        if scope!="all":
            raise ValueError("the 3-D volume family requires --scope all")
        answer=[]
        for primary in range(3):
            transverse=[axis for axis in range(3) if axis!=primary]
            for first in (-1,1):
                for second in (-1,1):
                    vector=[0,0,0];lengths=[1.,1.,1.]
                    vector[primary]=1
                    for axis,sign in zip(transverse,(first,second)):
                        vector[axis]=sign;lengths[axis]=1.75
                    answer.append((tuple(vector),tuple(lengths)))
        assert len(answer)==12
        return answer
    answer=[]
    for primary in range(3):
        if scope!="extra":
            vector=[0,0,0];vector[primary]=8 if family=="high" else 1
            answer.append((tuple(vector),(1.,1.,1.)))
        secondary_axes=([(primary+1)%3] if scope=="cyclic"
                        else [(primary+2)%3] if scope=="extra"
                        else [axis for axis in range(3) if axis!=primary])
        for secondary in secondary_axes:
            for sign in (-1,1):
                vector=[0,0,0]
                lengths=[1.,1.,1.]
                vector[primary]=7 if family=="high" else 1
                vector[secondary]=(4 if family=="high" else 1)*sign
                if family=="low":lengths[secondary]=1.75
                answer.append((tuple(vector),tuple(lengths)))
    assert len(answer)=={"cyclic":9,"extra":6,"all":15}[scope]
    return answer


def configs(scope,family):
    for mode,lengths in modes(scope,family):
        # Uniform has no slab; normal=1 is a metadata placeholder only.
        yield mode,lengths,1,"uniform"
        for normal in (1,2,3):
            for kind in ("smr_on","smr_off"):
                yield mode,lengths,normal,kind


def run(task):
    mode,lengths,normal,kind,n,block,binary,root=task
    name=run_name(mode,lengths,normal,n,kind)
    out=root/name
    if out.exists():
        if (out/"command.json").exists():
            import json
            if json.loads((out/"command.json").read_text()).get("returncode")==0:
                return name,"reused"
        return name,"existing incomplete run; inspect manually"
    command=[sys.executable,str(Path(__file__).with_name("run_rotation.py")),
             "--mode",*(str(v) for v in mode),"--normal",str(normal),
             "--lengths",*(str(v) for v in lengths),
             "--n",str(n),"--kind",kind,"--block-size",str(block),
             "--ranks","1","--binary",str(binary),"--out",str(out)]
    if kind!="uniform" and mode[normal-1]==0:
        command.append("--subface-ledger")
    result=subprocess.run(command,text=True,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    if out.exists():
        (out/"launcher.log").write_text(result.stdout)
    return name,"complete" if result.returncode==0 else f"FAILED {result.returncode}"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scope",choices=("cyclic","extra","all"),default="cyclic")
    parser.add_argument("--family",choices=("high","low","volume"),default="low")
    parser.add_argument("--n",type=int,choices=(32,64,128),default=32)
    parser.add_argument("--block-size",type=int,choices=(8,16),default=8)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--binary",type=Path,required=True)
    parser.add_argument("--out-root",type=Path,required=True)
    args=parser.parse_args()
    args.out_root.mkdir(parents=True,exist_ok=True)
    tasks=[(mode,lengths,normal,kind,args.n,args.block_size,args.binary,args.out_root)
           for mode,lengths,normal,kind in configs(args.scope,args.family)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run,task) for task in tasks]):
            name,status=future.result()
            print(name,status,flush=True)


if __name__=="__main__":
    main()
