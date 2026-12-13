#!/usr/bin/env python3
"""Generate resource-capped copies of the fixed 64-rank/node HD/MHD/FLD jobs."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
source = (HERE / "run_64rank_series_body.sh").read_text()
changes = {
    'job="$root/series64_n${nodes}_${PBS_JOBID:?}"':
        'job="$root/trio64_n${nodes}_${PBS_JOBID:?}"',
    'hd) cap=240 ;;': 'hd) cap=90 ;;',
    'mhd) cap=360 ;;': 'mhd) cap=120 ;;',
    'mhd_fld) cap=2400 ;;': 'mhd_fld) cap=300 ;;',
}
body = source
for old, new in changes.items():
    if body.count(old) != 1:
        raise ValueError(f"expected one source occurrence: {old}")
    body = body.replace(old, new)
(HERE / "run_trio64_repeat_body.sh").write_text(body)
for nodes in (1, 2, 4, 8, 16, 32, 64):
    pbs = f"""#!/bin/bash
#PBS -q SQUID
#PBS --group=K2513
#PBS -T intmpi
#PBS -b {nodes}
#PBS -l cpunum_job=64,elapstim_req=00:08:00
export WOR229_NODES={nodes}
exec bash "${{PBS_O_WORKDIR:?}}/run_trio64_repeat_body.sh"
"""
    (HERE / f"run_trio64_repeat_n{nodes}.pbs").write_text(pbs)
