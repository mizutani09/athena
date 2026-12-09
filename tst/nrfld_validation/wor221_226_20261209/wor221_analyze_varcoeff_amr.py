#!/usr/bin/env python3
"""Check the one-step variable-coefficient fixed-AMR solver control."""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import h5py
import numpy as np


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--time", type=float, default=0.0006)
parser.add_argument("--name", default="varcoeff_amr")
parser.add_argument("--strict", type=Path)
args = parser.parse_args()
root = args.root
out = Path(__file__).resolve().parent / f"wor221_{args.name}_results"
out.mkdir(exist_ok=True)
methods = ("fgmres_none", "fgmres_mg", "mg")
tags = lambda line: dict(re.findall(r"([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)", line))


def read_field(path):
    with h5py.File(path) as h:
        assert h["user_out_var"].dtype == np.dtype("float64"), path
        names = [x.decode() if isinstance(x, bytes) else str(x)
                 for x in h.attrs["VariableNames"]]
        arrays = {name: np.asarray(h["user_out_var"][i], dtype=float)
                  for i, name in enumerate(names)}
        dx1 = np.diff(h["x1f"][:], axis=1)
        dx2 = np.diff(h["x2f"][:], axis=1)
        dx3 = np.diff(h["x3f"][:], axis=1)
        volume = dx3[:, :, None, None] * dx2[:, None, :, None] * dx1[:, None, None, :]
        return dict(arrays=arrays, volume=volume, dx1=dx1, dx2=dx2, dx3=dx3,
                    levels=h["Levels"][:], locations=h["LogicalLocations"][:],
                    time=float(h.attrs["Time"]))


fields = {}
logs = {}
for method in methods:
    case = root / method
    assert (case / "complete.txt").exists(), case
    initial = next((case / "output").glob("*.fields.00000.athdf"))
    final = next((case / "output").glob("*.fields.00001.athdf"))
    fields[method] = (read_field(initial), read_field(final))
    logs[method] = (case / "stdout.log").read_text(errors="replace").splitlines()

reference = fields["fgmres_none"][1]
refu = reference["arrays"]["Er"]
vol = reference["volume"]
assert np.isfinite(refu).all() and refu.min() > 0
assert len(reference["levels"]) == 36
strict_field = None
if args.strict:
    assert (args.strict / "complete.txt").exists(), args.strict
    strict_field = read_field(next((args.strict / "output").glob("*.fields.00001.athdf")))
    assert math.isclose(strict_field["time"], args.time, rel_tol=1e-12)
    assert np.array_equal(reference["levels"], strict_field["levels"])
    assert np.array_equal(reference["locations"], strict_field["locations"])
    strict_log = (args.strict / "stdout.log").read_text(errors="replace").splitlines()
    strict_nr = [tags(s) for s in strict_log if s.startswith("[NR] status=") and "stage=0" in s]
    strict_linear = [tags(s) for s in strict_log if s.startswith("[LINEAR_FGMRES] ")]
    assert len(strict_nr) == 1 and strict_nr[0]["status"] == "converged"
    assert float(strict_nr[0]["final_max"]) <= 1e-12
    assert strict_linear and all(float(s["relative_residual"]) <= float(s["target"])
                                 for s in strict_linear)
if args.name == "varcoeff_stress":
    # PGen initial state, block-interior y faces only. The implicit solve
    # forms lagged coefficients after the explicit update; these are not those
    # actual production face coefficients.
    init = fields["fgmres_none"][0]
    e = init["arrays"]["Er"]
    sigma = init["arrays"]["sigma_R"]
    gx = 0.25 / init["dx1"][:, None, None, 1:-1] * (
        (e[:, 1:-1, 1:, 2:] - e[:, 1:-1, 1:, :-2])
        + (e[:, 1:-1, :-1, 2:] - e[:, 1:-1, :-1, :-2]))
    gy = (e[:, 1:-1, 1:, 1:-1] - e[:, 1:-1, :-1, 1:-1]) \
        / init["dx2"][:, None, :-1, None]
    gz = 0.25 / init["dx3"][:, 1:-1, None, None] * (
        (e[:, 2:, 1:, 1:-1] - e[:, :-2, 1:, 1:-1])
        + (e[:, 2:, :-1, 1:-1] - e[:, :-2, :-1, 1:-1]))
    gradient = np.sqrt(gx*gx + gy*gy + gz*gz)
    eface = 0.5 * (e[:, 1:-1, 1:, 1:-1] + e[:, 1:-1, :-1, 1:-1])
    left = sigma[:, 1:-1, 1:, 1:-1]
    right = sigma[:, 1:-1, :-1, 1:-1]
    arithmetic = 0.5 * (left + right)
    larger, smaller = np.maximum(left, right), np.minimum(left, right)
    harmonic = smaller * (2.0 / (1.0 + smaller/larger))
    cap = (4.0/3.0) / init["dx2"][:, None, :-1, None]
    sigmaface = np.minimum(arithmetic, np.maximum(harmonic, cap))
    r = gradient / (sigmaface * eface)
    lam = (2.0 + r) / (6.0 + 3.0*r + r*r)
    c_code = 2.99792458e10 / math.sqrt(1.0e7/1.0e-7)
    q = c_code * lam / sigmaface * args.time \
        / (init["dx2"][:, None, :-1, None] ** 2)
    quantiles = [0, 0.1, 0.5, 0.9, 1]
    (out / "initial_interior_yface_limiter.json").write_text(json.dumps(dict(
        face_count=int(r.size), quantiles=quantiles,
        R=[float(x) for x in np.quantile(r, quantiles)],
        lambda_=[float(x) for x in np.quantile(lam, quantiles)],
        q_y=[float(x) for x in np.quantile(q, quantiles)],
        note="Initial PGen cell states at block-interior y faces only; not actual lagged coefficients after explicit update. Face E is arithmetic mean; full 3D face-gradient and source face-opacity rule are used."), indent=2) + "\n")
rows = []
for method in methods:
    case = root / method
    initial, final = fields[method]
    assert initial["time"] == 0.0 and math.isclose(final["time"], args.time, rel_tol=1e-12)
    assert np.array_equal(reference["levels"], final["levels"])
    assert np.array_equal(reference["locations"], final["locations"])
    assert np.array_equal(initial["levels"], final["levels"])
    assert np.array_equal(initial["locations"], final["locations"])
    assert np.array_equal(fields["fgmres_none"][0]["arrays"]["Er"], initial["arrays"]["Er"])
    u = final["arrays"]["Er"]
    assert np.isfinite(u).all() and u.min() > 0
    log = logs[method]
    nr = [tags(s) for s in log if s.startswith("[NR] status=") and "stage=0" in s]
    lin = [tags(s) for s in log if s.startswith("[LINEAR_FGMRES] ")]
    assert len(nr) == 1 and nr[0]["status"] == "converged", method
    if method == "mg":
        assert not lin
    else:
        assert lin and all(math.isfinite(float(s["relative_residual"]))
                           and float(s["relative_residual"]) <= float(s["target"])
                           for s in lin), method
    e0 = float(np.sum(initial["arrays"]["Er"] * initial["volume"]))
    e1 = float(np.sum(u * final["volume"]))
    diff = u - refu
    if strict_field:
        strict_u = strict_field["arrays"]["Er"]
        strict_diff = u - strict_u
        strict_l1 = float(np.sum(np.abs(strict_diff)*vol)/np.sum(np.abs(strict_u)*vol))
        strict_linf = float(np.max(np.abs(strict_diff))/np.max(np.abs(strict_u)))
    else:
        strict_l1, strict_linf = "", ""
    rows.append(dict(solver=method, physical_time=final["time"], leaf_blocks=len(final["levels"]),
                     active_cells=u.size, min_Er=float(u.min()), max_Er=float(u.max()),
                     initial_sigma_r_min=float(initial["arrays"]["sigma_R"].min()),
                     initial_sigma_r_max=float(initial["arrays"]["sigma_R"].max()),
                     Er_integral_relative_change=(e1-e0)/e0,
                     relative_l1_vs_no_pc=float(np.sum(np.abs(diff)*vol)/np.sum(np.abs(refu)*vol)),
                     relative_linf_vs_no_pc=float(np.max(np.abs(diff))/np.max(np.abs(refu))),
                     relative_l1_vs_strict=strict_l1,
                     relative_linf_vs_strict=strict_linf,
                     newton_iterations=int(nr[0]["iterations"]),
                     newton_final_l2=float(nr[0]["final_l2"]),
                     newton_final_max=float(nr[0]["final_max"]),
                     fgmres_iterations=sum(int(s["iterations"]) for s in lin) if lin else "",
                     max_true_linear_residual=max((float(s["relative_residual"]) for s in lin), default=""),
                     backup_events=sum(any(term in s for term in (
                         "[NR_BACKWARD_RETRY]", "[NR_TANGENTIAL_FULL_RETRY]",
                         "[NR_TANGENTIAL_DIRECTION_REJECTED]", "[NR_RELAXED]")) for s in log),
                     input_sha256=hashlib.sha256((case / "input.used").read_bytes()).hexdigest(),
                     final_hdf_sha256=hashlib.sha256(next((case / "output").glob("*.fields.00001.athdf")).read_bytes()).hexdigest()))

with (out / "wor221_varcoeff_amr_solver_control.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row)
