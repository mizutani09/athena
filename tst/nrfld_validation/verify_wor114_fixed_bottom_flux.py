#!/usr/bin/env python3
"""Exercise the opt-in solar lower-face flux in a two-rank 3D smoke case."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from verify_wor114_solar_option import fields, set_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--flux-cgs", type=float, default=6.3e10)
    args = parser.parse_args()
    binary = args.binary.resolve()
    data = args.data.resolve()
    source = args.input.read_text()
    for section, key, value in (
            ("mesh", "nx1", "32"), ("mesh", "nx2", "32"),
            ("mesh", "nx3", "16"), ("meshblock", "nx1", "8"),
            ("meshblock", "nx2", "8"), ("meshblock", "nx3", "8"),
            ("time", "nlim", "2"), ("time", "ncycle_out", "2"),
            ("output7", "dt", "1.0e-8"), ("output8", "dt", "1.0e-8"),
            ("problem", "rad_flux_cgs", str(args.flux_cgs))):
        source = set_value(source, section, key, value)
    source = set_value(source, "problem", "reconstruct_top_face_opacity", "false")
    source = re.sub(r"(?m)^exact_bottom_radiative_flux\s*=.*$", "", source)
    report = {
        "flux_cgs": args.flux_cgs,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "generated_input_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "runs": {},
    }
    outputs = {}
    with tempfile.TemporaryDirectory(prefix="wor114_fixed_bottom_") as temp:
        root = Path(temp)
        for mode in ("default", "false", "true"):
            run = root / mode
            run.mkdir()
            (run / "data").symlink_to(data, target_is_directory=True)
            current = source if mode == "default" else set_value(
                source, "problem", "exact_bottom_radiative_flux", mode)
            (run / "athinput").write_text(current)
            proc = subprocess.run(
                ["mpirun", "-n", "2", str(binary), "-i", "athinput"],
                cwd=run, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, check=False)
            log = proc.stdout
            if proc.returncode or "FATAL ERROR" in log or \
                    "Terminating on cycle limit" not in log:
                raise RuntimeError(f"{mode} failed:\n{log}")
            statuses = re.findall(r"\[NR\] status=([^\s]+)", log)
            physical = [x for x in statuses if x != "dt_zero_initialization"]
            if len(physical) < 2 or any(x != "converged" for x in physical):
                raise AssertionError((mode, statuses))
            residuals = []
            for line in log.splitlines():
                if line.startswith("[LINEAR_FGMRES] "):
                    values = dict(re.findall(r"(\w+)=([^\s]+)", line))
                    residual = float(values["relative_residual"])
                    limit = float(values["inexact_cap"] if
                                  values["inexact_accept"] == "1" else values["target"])
                    if not np.isfinite(residual) or residual > limit*(1.0+1e-12):
                        raise AssertionError((mode, line))
                    residuals.append(residual)
            paths = sorted(run.glob("*.prim_full.*.athdf"))
            if len(paths) < 2:
                raise AssertionError((mode, paths))
            outputs[mode] = fields(paths[-1])
            report["runs"][mode] = {
                "input_sha256": hashlib.sha256(current.encode()).hexdigest(),
                "newton_statuses": statuses,
                "linear_true_residual_max": max(residuals, default=None),
                "final_time": float(outputs[mode]["time"]),
            }
    names = outputs["default"].keys()
    if any(names != output.keys() for output in outputs.values()):
        raise AssertionError("HDF field names differ")
    if any(not np.isfinite(a).all() for output in outputs.values()
           for a in output.values()):
        raise AssertionError("nonfinite output")
    report["default_false_identical"] = all(np.array_equal(
        outputs["default"][name], outputs["false"][name]) for name in names)
    report["true_changes_fields"] = [name for name in names if name != "time"
        and not np.array_equal(outputs["default"][name], outputs["true"][name])]
    if not report["default_false_identical"] or not report["true_changes_fields"]:
        raise AssertionError(report)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
