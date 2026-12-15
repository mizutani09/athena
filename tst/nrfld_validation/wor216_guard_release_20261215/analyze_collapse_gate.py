#!/usr/bin/env python3
"""Summarize the archived WOR-124 one-step restart health gate."""
import argparse
import csv
import re
from pathlib import Path


# Athena++ built-in HST columns precede these pgen-registered columns.
HISTORY = {
    "rho_max": 15, "P_max": 16, "Er_max": 17, "Er_min": 18,
    "Tgas_max": 19, "Trad_max": 20, "B_max": 21, "gas_mass": 22,
    "rho_min": 28, "Eint_gas_cgs": 30, "Erad_tot_cgs": 33,
}


def read_mode(root, mode):
    run = root / f"{mode}_run_v2"
    log = (run / "run.log").read_text()
    if "FATAL ERROR" in log or "cycle=22554" not in log:
        raise ValueError(f"{mode}: fatal or did not reach cycle 22554")
    if "exit_code=0" not in (run / "status.txt").read_text():
        raise ValueError(f"{mode}: nonzero process status")
    nr = re.findall(r"\[NR\] status=(\w+) iterations=(\d+).*?cycle=22553.*?stage=0", log)
    if len(nr) != 1 or nr[0][0] != "converged":
        raise ValueError(f"{mode}: final implicit step did not converge")
    fg = [int(s) for s in re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+)", log)]
    hst = [float(x) for x in (run / "refine_10cycle.hst").read_text().splitlines()[-1].split()]
    return {
        "mode": mode,
        "completed_cycle": 22554,
        "newton_iterations": int(nr[0][1]),
        "fgmres_iterations": sum(fg),
        "full_solve_retry_count": log.count("[NR_TANGENTIAL_FULL_RETRY]"),
        "wall_with_restart_io_s": float(re.search(r"wall_seconds=([\d.]+)", (run / "time.txt").read_text()).group(1)),
        **{key: hst[index] for key, index in HISTORY.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = [read_mode(args.raw, mode) for mode in ("fixed", "candidate")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
