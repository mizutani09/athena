#!/usr/bin/env python3
"""A/B every acyclic subset of the three historical RK task dependencies."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np


CHANGES = (
    ("if (rad_source_before_boundary) fldadv_ready = INT_FLDADV;",
     "if (rad_source_before_boundary) fldadv_ready = SETPHYSB_FLDADV;"),
    ("AddTask(SEND_FLDADV,rad_source_before_boundary ? SRC_TERM : INT_FLDADV);",
     "AddTask(SEND_FLDADV,INT_FLDADV);"),
    ("AddTask(SETB_FLDADV,(RECV_FLDADV|SEND_FLDADV));",
     "AddTask(SETB_FLDADV,RECV_FLDADV);"),
)
# bit 1 without bit 2 creates SRC_TERM -> SEND_FLDADV -> SETPHYSB_FLDADV
# -> SRC_TERM, so the graph is invalid rather than a physical control.
VALID = ("000", "001", "010", "011", "110", "111")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-source", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=["001", "010", "011", "110"])
    args = parser.parse_args()
    assert all(bits in VALID for bits in args.variants)
    args.out.mkdir(parents=True, exist_ok=True)
    src = args.out / "working_source"
    if not src.exists():
        shutil.copytree(args.base_source, src, symlinks=True)
    cpp = src / "src/task_list/time_integrator.cpp"
    original = (args.base_source / "src/task_list/time_integrator.cpp").read_text()
    for fixed, old in CHANGES:
        assert original.count(fixed) == 1, fixed
    summary = {"base_source": str(args.base_source), "input_sha256": digest(args.input),
               "bit_order": ["SRC_TERM waits for radiation boundary",
                             "SEND_FLDADV waits only for explicit advection",
                             "SETB_FLDADV waits only for receive"],
               "invalid_cyclic_graph_variants": ["100", "101"], "cases": {}}
    for bits in args.variants:
        case = args.out / bits
        case.mkdir(exist_ok=True)
        code = original
        for bit, (fixed, old) in zip(bits, CHANGES):
            if bit == "1":
                code = code.replace(fixed, old)
        cpp.write_text(code)
        with (case / "build.log").open("w") as log:
            subprocess.run(["make", "-j1"], cwd=src, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=600)
        binary = src / "bin/athena"
        shutil.copy2(binary, case / "athena")
        with (case / "run.log").open("w") as log:
            subprocess.run([str(case / "athena"), "-i", str(args.input), "-d", str(case),
                            "time/tlim=1", "time/nlim=1000"], cwd=case,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
        hst = case / "nrfld_closed_box.hst"
        a = np.loadtxt(hst)
        assert a.shape[0] == 29, (bits, a.shape)
        m0, m1 = a[0, 17], a[-1, 17]
        e0, e1 = a[0, 18], a[-1, 18]
        summary["cases"][bits] = {
            "source_task_cpp_sha256": digest(cpp), "binary_sha256": digest(case / "athena"),
            "history_sha256": digest(hst), "log_sha256": digest(case / "run.log"),
            "cycles": a.shape[0]-1, "final_mass_rel": (m1-m0)/m0,
            "final_total_energy_rel": (e1-e0)/e0,
            "max_abs_mass_rel": float(np.max(np.abs(a[:, 17]/m0-1))),
            "max_abs_total_energy_rel": float(np.max(np.abs(a[:, 18]/e0-1))),
        }
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        print(bits, summary["cases"][bits]["final_mass_rel"],
              summary["cases"][bits]["final_total_energy_rel"], flush=True)


if __name__ == "__main__":
    main()
