#!/usr/bin/env python3
"""Generate the fixed-workload MHD-only repeat jobs for SQUID."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
for nodes in (1, 2, 4, 8, 16, 32, 64):
    path = HERE / f"run_mhd64_repeat_n{nodes}.pbs"
    path.write_text(f"""#!/bin/bash
#PBS -q SQUID
#PBS --group=K2513
#PBS -T intmpi
#PBS -b {nodes}
#PBS -l cpunum_job=64,elapstim_req=00:05:00
export WOR229_NODES={nodes}
exec bash "${{PBS_O_WORKDIR:?}}/run_mhd64_repeat_body.sh"
""")
    print(path)
