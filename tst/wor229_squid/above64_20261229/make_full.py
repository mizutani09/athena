#!/usr/bin/env python3
"""Generate a full SQUID PBS job only for a passed/inspected node count."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("nodes", type=int, choices=(96, 128))
a = p.parse_args()
out = Path(__file__).resolve().parent / f"full_n{a.nodes}.pbs"
out.write_text(f"""#!/bin/bash
#PBS -q SQUID
#PBS --group=K2513
#PBS -T intmpi
#PBS -b {a.nodes}
#PBS -l cpunum_job=64,elapstim_req=00:10:00
export WOR229_NODES={a.nodes}
exec bash "${{PBS_O_WORKDIR:?}}/full_body.sh"
""")
print(out)
