#!/usr/bin/env python3
"""Validate and archive same-binary native/Lis NR-FLD performance pairs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from collect_wor199_performance import linear_log, scaled_diff


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-root", required=True, type=Path)
    p.add_argument("--lis-root", required=True, type=Path)
    p.add_argument("--output-prefix", required=True, type=Path)
    args = p.parse_args()
    manifests = [json.loads((root / "manifest.json").read_text())
                 for root in (args.native_root, args.lis_root)]
    native, lis = manifests
    if any(m["status"] != "passed" for m in manifests):
        raise ValueError("Performance suite not fully passed")
    for key in ("cases", "ranks", "resolution", "block", "steps", "warmup", "repeat",
                "dt", "mode"):
        if native["options"][key] != lis["options"][key]:
            raise ValueError(f"Physics/measurement option differs: {key}")
    if native["options"]["linear_solver"] != "fgmres" or (
            lis["options"]["linear_solver"] != "lis_user"):
        raise ValueError("Unexpected solver pairing")
    rows = []
    nmap = {(r["case"], r["ranks"], r["repeat"]): r for r in native["runs"]}
    lmap = {(r["case"], r["ranks"], r["repeat"]): r for r in lis["runs"]}
    if nmap.keys() != lmap.keys():
        raise ValueError("Run matrices differ")
    for (case, ranks, repeat), nr in sorted(nmap.items()):
        lr = lmap[(case, ranks, repeat)]
        if nr["status"] != "passed" or lr["status"] != "passed":
            raise ValueError(f"Failed run: {case}, {ranks}, {repeat}")
        nb = native["builds"][case]["binary_sha256"]
        lb = lis["builds"][case]["binary_sha256"]
        if nb != lb:
            raise ValueError(f"Binary differs for {case}")
        nd = args.native_root / f"{case}_p{ranks}_r{repeat}"
        ld = args.lis_root / f"{case}_p{ranks}_r{repeat}"
        ns, ni, nres = linear_log(nd / "run.log", "native_fgmres")
        ls, li, lres = linear_log(ld / "run.log", "lis_fgmres_mg")
        if ns != ls or ni != li or max(nres, lres) > 1e-10:
            raise ValueError(f"Linear solve mismatch: {case}, {ranks}, {repeat}")
        nt = nr["metrics"]["seconds_per_step"]
        lt = lr["metrics"]["seconds_per_step"]
        rows.append(dict(case=case, ranks=ranks, repeat=repeat,
                         steps=nr["measured_steps"],
                         native_seconds_per_step=nt, lis_seconds_per_step=lt,
                         speedup=nt/lt, linear_solves=ns,
                         linear_iterations=ni, native_max_true_residual=nres,
                         lis_max_true_residual=lres,
                         final_field_scaled_difference=scaled_diff(nd, ld),
                         binary_sha256=nb,
                         native_input_sha256=nr["input_sha256"],
                         lis_input_sha256=lr["input_sha256"]))
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {"native_root": str(args.native_root.resolve()),
               "lis_root": str(args.lis_root.resolve()),
               "native_commit": native["git"]["commit"],
               "lis_commit": lis["git"]["commit"],
               "conditions": {k: native["options"][k] for k in
                              ("cases", "ranks", "resolution", "block", "steps",
                               "warmup", "repeat", "dt", "mode")},
               "speedup_median_by_case": {case: median(r["speedup"] for r in rows
                                                    if r["case"] == case)
                                          for case in sorted({r["case"] for r in rows})}}
    prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2)+"\n")
    print(prefix, len(rows), summary["speedup_median_by_case"])


if __name__ == "__main__":
    main()
