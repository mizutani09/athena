#!/usr/bin/env python3
"""Check the Lis-free Schur default and fixed-PC native BiCGSTAB guard."""
import argparse
import csv
from pathlib import Path
import re
import subprocess

from wor199_flat_grid_gate import make_input
from wor200_dimension_gate import LAYOUTS, payload


def run(binary, folder, text, ranks=2):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "athinput").write_text(text)
    with (folder / "run.log").open("w") as log:
        proc = subprocess.run(["mpirun", "-np", str(ranks), str(binary), "-i",
                               "athinput"], cwd=folder, stdout=log,
                              stderr=subprocess.STDOUT, timeout=90)
    output = (folder / "run.log").read_text()
    diagnostics = [line for line in output.splitlines() if line.startswith(
        ("[LINEAR_FGMRES]", "[LINEAR_BICGSTAB]", "[LINEAR_PCG]"))]
    history = folder / "nrfld_diff_amr_interface.hst"
    return dict(returncode=proc.returncode, completed="cycle=4" in output,
                fatal="FATAL ERROR" in output,
                iterations="/".join(re.search(r"iterations=(\d+)", line).group(1)
                                    for line in diagnostics),
                max_relative_residual=max((float(m.group(1)) for line in diagnostics
                    if (m := re.search(
                        r"(?:true_relative_residual|relative_residual)=([\deE+.-]+)",
                        line))), default=""),
                history=history.read_bytes() if history.exists() else b"",
                output=output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    base = make_input((16, 16, 16), (8, 8, 8), (1., 1., 1.),
                      "fgmres", "mg_vcycle", "user")
    variants = {
        "implicit_default": base.replace("linear_solver = fgmres", "")
                                .replace("linear_preconditioner = mg_vcycle", ""),
        "explicit_fgmres_mg": base,
        "explicit_direct_mg": base.replace("linear_solver = fgmres",
                                           "linear_solver = mg")
                                  .replace("linear_preconditioner = mg_vcycle", ""),
        "bicgstab_mg_rejected": base.replace("linear_solver = fgmres",
                                             "linear_solver = bicgstab"),
    }
    for name, axis, mesh, block, extent in LAYOUTS[:2]:
        explicit = payload(mesh, block, extent, axis,
                           "fgmres", "jacobi", "user")
        variants[f"explicit_{name}"] = explicit
        variants[f"implicit_{name}"] = (explicit.replace("linear_solver = fgmres", "")
                                            .replace("linear_preconditioner = jacobi", ""))
    pcg = make_input((8, 8, 8), (8, 8, 8), (1., 1., 1.),
                     "fgmres", "mg_vcycle", "user")
    variants["legacy_uniform_pcg"] = (pcg.replace("linear_solver = fgmres", "")
                                      .replace("linear_preconditioner = mg_vcycle", "")
                                      + "\n<nrfld>\nuniform_pcg = true\n")
    results = {name: run(binary, args.out / name, text,
                         1 if name == "legacy_uniform_pcg" else 2)
               for name, text in variants.items()}
    expected = results["explicit_fgmres_mg"]
    rows = []
    for name, data in results.items():
        rejected = name.endswith("rejected")
        passed = (not data["completed"] and "Setup complete" not in data["output"]
                  and "fixed linear preconditioner" in data["output"] if rejected else
                  data["returncode"] == 0 and data["completed"]
                  and not data["fatal"] and bool(data["history"]))
        reference = expected if name == "implicit_default" else results.get(
            name.replace("implicit_", "explicit_")) if name.startswith("implicit_") else None
        if reference is not None:
            passed = passed and data["history"] == reference["history"]
            passed = passed and data["iterations"] == reference["iterations"]
            passed = passed and "preconditioner=" in data["output"]
        if name == "legacy_uniform_pcg":
            passed = passed and ("[SCHUR_DRIVER] solver=uniform_pcg "
                                 "mg_backend=0 mg_hierarchy=0 "
                                 "post_schur_smooth=0 reasons=none"
                                 in data["output"])
        row = dict(case=name, cycles=4 if data["completed"] else 0,
                   iterations=data["iterations"],
                   max_relative_residual=data["max_relative_residual"],
                   same_history_as_explicit_fgmres=(
                       data["history"] == reference["history"]
                       if reference is not None and data["history"] else ""),
                   status="pass" if passed else "failed")
        rows.append(row)
        print(row, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
