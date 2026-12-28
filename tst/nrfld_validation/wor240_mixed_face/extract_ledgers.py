#!/usr/bin/env python3
"""Extract one-step mixed-frame ledgers from full solver logs."""
import csv
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUNS=Path("/home/kosuke/simulation/wor240_runs_20261229")
for label,prefix in (("opaque","one_step_ledger_opaque_variable_n64"),
                     ("high_v_qstress20","one_step_high_v_qstress20_n64")):
    rows=[]
    for s in "ABC":
        log=(RUNS/f"{prefix}_{s}"/"run.log").read_text(errors="replace")
        line=next(x for x in log.splitlines() if x.startswith("[MIXED_IMPLICIT_LEDGER]"))
        pairs=re.findall(r"([a-z_]+)=([^ ]+)",line)
        rows.append({"scheme":s,**dict(pairs)})
    path=HERE/"results"/f"one_step_ledger_{label}.csv"
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(path)
