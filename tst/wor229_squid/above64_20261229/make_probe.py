#!/usr/bin/env python3
"""Generate a bounded SQUID PBS gate for a single node count."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("nodes", type=int, choices=(65, 80, 96, 128))
a = p.parse_args()
out = Path(__file__).resolve().parent / f"probe_n{a.nodes}.pbs"
out.write_text(f"""#!/bin/bash
#PBS -q SQUID
#PBS --group=K2513
#PBS -T intmpi
#PBS -b {a.nodes}
#PBS -l cpunum_job=64,elapstim_req=00:04:00
export WOR229_NODES={a.nodes}
exec bash "${{PBS_O_WORKDIR:?}}/probe_body.sh"
""")
print(out)
