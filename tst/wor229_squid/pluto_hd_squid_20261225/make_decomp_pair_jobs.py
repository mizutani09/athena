#!/usr/bin/env python3
"""Generate one paired decomposition pilot per weak-scaling size."""
from pathlib import Path

here = Path(__file__).resolve().parent
for n in (1, 2, 4, 8, 16, 32, 64):
    (here / f"pair_n{n}.pbs").write_text(f"""#!/bin/bash
#PBS -q SQUID
#PBS --group=K2513
#PBS -T intmpi
#PBS -b {n}
#PBS -l cpunum_job=64,elapstim_req=00:45:00
EXPECTED_NODES={n} exec bash "${{PBS_O_WORKDIR:?}}/run_decomp_pair.sh"
""")
