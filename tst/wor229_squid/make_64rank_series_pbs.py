#!/usr/bin/env python3
"""Generate reproducible SQUID wrappers for the 64-rank/node series."""
from pathlib import Path
import sys

SIZES = (1, 2, 4, 8, 16, 32, 64, 128)
root = Path(__file__).resolve().parent
for nodes in SIZES:
    body = f"""#!/bin/bash
#PBS -q SQUID
#PBS --group=K2513
#PBS -T intmpi
#PBS -b {nodes}
#PBS -l cpunum_job=64,elapstim_req=00:45:00
export WOR229_NODES={nodes}
exec bash "${{PBS_O_WORKDIR:?}}/run_64rank_series_body.sh"
"""
    (root / f"run_64rank_series_n{nodes}.pbs").write_text(body)

if len(sys.argv) > 1 and sys.argv[1] == "probe128":
    body = """#!/bin/bash
#PBS -q SQUID
#PBS --group=K2513
#PBS -T intmpi
#PBS -b 128
#PBS -l cpunum_job=64,elapstim_req=00:05:00
export WOR229_NODES=128
exec bash "${PBS_O_WORKDIR:?}/run_64rank_series_probe_body.sh"
"""
    (root / "run_64rank_series_probe_n128.pbs").write_text(body)
