#!/usr/bin/env python3
"""Analyze existing WOR-216 oblique Fourier-mode HDF and discrete flux logs."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re

import h5py
import numpy as np

MASK = {"A": 1, "B": 2, "C": 3, "D": 7}
MU_ONE_AXIS = (2.99792458e10 / math.sqrt(1e7 / 1e-7)) / (3 * 4 * 4e10 * 1e-7) * (2 * math.pi)**2
D_COEFF = MU_ONE_AXIS / (2 * math.pi)**2
FLUX_SCALE = D_COEFF * .05 * 2 * math.pi
FACES = (.25, .75)


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def parse_fields(line):
    return dict(re.findall(r"(\w+)=([\w.+-]+)", line))


def exact_for_block(edges, case, decay):
    centers = [(.5*(e[1:]+e[:-1])) for e in edges]
    widths = [np.diff(e) for e in edges]
    shape = ((1, 1, len(centers[0])), (1, len(centers[1]), 1),
             (len(centers[2]), 1, 1))
    phase = 0.0
    avg = 1.0
    for axis, bit in enumerate((1, 2, 4)):
        if MASK[case] & bit:
            phase = phase + 2*math.pi*centers[axis].reshape(shape[axis])
            avg = avg * np.sinc(widths[axis]).reshape(shape[axis])
    return 1 + .05*decay*avg*np.cos(phase), widths, centers


def analyze_run(directory):
    info = json.loads((directory / "command.json").read_text())
    m = re.fullmatch(r"([ABCD])_n(32|64|128)_(uniform|smr_on|smr_off)(?:_v[234]|_b16(?:_v2)?)?", directory.name)
    if not m:
        raise ValueError(f"unrecognized run directory: {directory}")
    case, n, kind = m[1], int(m[2]), m[3]
    block_size = int(info.get("meshblock_size", 16 if "_b16" in directory.name else 8))
    history_path = next(directory.glob("*.hst"))
    history = np.atleast_2d(np.loadtxt(history_path, comments="#"))
    times = history[:, 0]
    if abs(times[-1] - .003) > 1e-12:
        raise ValueError(f"wrong final time: {directory} {times[-1]}")
    if not np.allclose(np.diff(times), .00025, atol=1e-13):
        raise ValueError(f"time sequence differs: {directory}")
    decay = np.prod(1 / (1 + MU_ONE_AXIS * MASK[case].bit_count() * np.diff(times)))
    final_path = sorted(directory.glob("*.fields.*.athdf"))[-1]
    regions = {name: [0., 0., 0.] for name in ("global", "coarse", "fine", "interface_band")}
    initial_path = sorted(directory.glob("*.fields.*.athdf"))[0]
    min_er = math.inf
    blocks = 0
    max_initial_error = 0.
    for path, initial in ((initial_path, True), (final_path, False)):
        with h5py.File(path) as h:
            if h["user_out_var"].dtype != np.dtype("float64"):
                raise ValueError(f"not double HDF: {path}")
            names = [q.decode() if isinstance(q, bytes) else q
                     for q in h.attrs["VariableNames"]]
            er_index = names.index("Er")
            if abs(float(h.attrs["Time"]) - (0. if initial else .003)) > 1e-12:
                raise ValueError(f"wrong snapshot time: {path}")
            for b in range(len(h["Levels"])):
                edges = [np.asarray(h[f"x{axis}f"][b], dtype=float)
                         for axis in (1, 2, 3)]
                exact, widths, centers = exact_for_block(edges, case, 1. if initial else decay)
                values = np.asarray(h["user_out_var"][er_index, b], dtype=float)
                err = values-exact
                if initial:
                    max_initial_error = max(max_initial_error, float(np.max(abs(err))))
                    continue
                blocks += 1
                min_er = min(min_er, float(np.min(values)))
                volume = widths[2][:, None, None] * widths[1][None, :, None] * widths[0][None, None, :]
                x = centers[0]
                masks = {"global": np.ones_like(x, dtype=bool),
                         "coarse": (x < .25) | (x > .75),
                         "fine": (x > .25) & (x < .75),
                         "interface_band": (abs(x-.25) <= 2/n) | (abs(x-.75) <= 2/n)}
                for name, mask in masks.items():
                    if not np.any(mask):
                        continue
                    v = volume[:, :, mask]
                    e = err[:, :, mask]
                    regions[name][0] += float(np.sum(abs(e)*v))
                    regions[name][1] += float(np.sum(e*e*v))
                    regions[name][2] += float(np.sum(v))
                    regions[name].append(float(np.max(abs(e))))
    mpi_logs = sorted(directory.glob("mpi-*.log"))
    log = "\n".join(f.read_text() for f in mpi_logs) if mpi_logs else (directory / "run.log").read_text()
    statuses = [parse_fields(s) for s in log.splitlines() if s.startswith("[NR] status=")]
    if any(q.get("status") not in ("dt_zero_initialization", "converged") for q in statuses):
        raise ValueError(f"nonconverged status: {directory}")
    active = [q for q in statuses if q.get("status") != "dt_zero_initialization"
              and "final_l2" in q and "iterations" in q]
    if not active or any(q["status"] != "converged" for q in active):
        raise ValueError(f"Newton failure: {directory}")
    if "[NR_TANGENTIAL_FULL_RETRY]" in log or "[NR_TANGENTIAL_DIRECTION_REJECTED]" in log:
        raise ValueError(f"tangential retry/rejection in {directory}")
    fgmres = [parse_fields(s) for s in log.splitlines() if s.startswith("[LINEAR_FGMRES]")]
    fgmres = [q for q in fgmres if "iterations" in q and "relative_residual" in q]
    cfg = next((parse_fields(s) for s in log.splitlines() if s.startswith("[NRFLD_CONSERVATIVE_CONFIG]")), {})
    if kind != "uniform" and cfg.get("tangential_reconstruction") != ("1" if kind == "smr_on" else "0"):
        raise ValueError(f"unexpected tangential configuration: {directory} {cfg}")
    face_groups = {}
    subfaces = []
    face_files = sorted(directory.glob("face_rank_*.log"))
    face_lines = (s for f in face_files for s in f.read_text().splitlines()) if face_files else log.splitlines()
    for s in face_lines:
        if s.startswith("[NR_INTERFACE_LEDGER]"):
            q = parse_fields(s)
            block_width = block_size/n
            iy = int(math.floor(float(q["x2min"])/block_width+1e-9))
            iz = int(math.floor(float(q["x3min"])/block_width+1e-9))
            for face in FACES:
                key = (int(q["cycle"]), face, iy, iz)
                g = face_groups.setdefault(key, [0., 0., float(q["dt"])])
                if abs(float(q["x1max"])-face) < 1e-12:
                    g[0] += float(q["xplus_delta"])
                if abs(float(q["x1min"])-face) < 1e-12:
                    g[1] += float(q["xminus_delta"])
        elif s.startswith("[NR_SUBFACE_FLUX]"):
            q = parse_fields(s)
            subfaces.append({"case": case, "root_nx": n, "kind": kind,
                             "cycle": int(q["cycle"]), "x": float(q["x"]),
                             "y": float(q["y"]), "z": float(q["z"]),
                             "area": float(q["area"]),
                             "inward_flux": float(q["inward_flux"]),
                             "flux_over_DAk": float(q["inward_flux"])/FLUX_SCALE})
    mismatches = [abs(a+b)/(abs(a)+abs(b)) for a,b,_ in face_groups.values()
                  if abs(a)+abs(b) > 0]
    absolute_mismatch = max((abs(a+b) for a,b,_ in face_groups.values()), default=0.)
    physical_mismatch = max((abs(a+b)/(dt*(block_size/n)**2*FLUX_SCALE)
                             for a,b,dt in face_groups.values()), default=0.)
    if kind != "uniform" and not mismatches:
        raise ValueError(f"missing face ledger {directory}")
    if case == "B" and kind != "uniform" and not subfaces:
        raise ValueError(f"missing subface flux {directory}")
    totals = regions["global"]
    if min_er <= 0:
        raise ValueError(f"lost positivity {directory}")
    row = {"case": case, "root_nx": n, "finest_nx": 2*n, "kind": kind,
           "meshblock_size": block_size,
           "steps": len(times)-1, "blocks": blocks,
           "L1": totals[0]/totals[2], "L2": math.sqrt(totals[1]/totals[2]),
           "Linf": max(totals[3:]), "min_Er": min_er,
           "initial_max_error": max_initial_error,
           "max_energy_relative_drift": float(np.max(abs(history[:,11]-history[0,11]))/abs(history[0,11])),
           "newton_solves": len(active),
           "newton_log_complete": len(active) == len(times)-1,
           "max_newton_iterations": max(int(q["iterations"]) for q in active),
           "max_nonlinear_l2": max(float(q["final_l2"]) for q in active),
           "fgmres_solves": len(fgmres),
           "fgmres_log_complete": len(fgmres) == len(times)-1,
           "fgmres_total_iterations": sum(int(q["iterations"]) for q in fgmres),
           "max_fgmres_relative_residual": max(float(q["relative_residual"]) for q in fgmres),
           "max_face_mismatch": max(mismatches) if mismatches else "",
           "max_patch_absolute_mismatch": absolute_mismatch if mismatches else "",
           "max_patch_mismatch_over_DAk": physical_mismatch if mismatches else "",
           "subface_abs_mean_over_DAk": (
               sum(abs(q["inward_flux"])*q["area"] for q in subfaces)/
               sum(q["area"] for q in subfaces)/FLUX_SCALE) if subfaces else "",
           "subface_max_over_DAk": max(abs(q["flux_over_DAk"]) for q in subfaces) if subfaces else "",
           "wall_seconds": info["wall_seconds"],
           "binary_sha256": info["binary_sha256"],
           "input_sha256": info["input_sha256"],
           "run_path": str(directory)}
    regional = []
    for name, (l1num, l2num, vol, *maxvals) in regions.items():
        regional.append({"case": case, "root_nx": n, "finest_nx": 2*n,
                         "kind": kind, "meshblock_size": block_size,
                         "region": name, "volume": vol,
                         "volume_fraction": vol/totals[2],
                         "regional_L1": l1num/vol,
                         "regional_L2": math.sqrt(l2num/vol),
                         "regional_Linf": max(maxvals),
                         "contribution_to_global_L1": l1num/totals[2],
                         "interface_halfwidth": 2/n if name == "interface_band" else ""})
    return row, regional, subfaces


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, regional, subfaces = [], [], []
    directories = sorted(a.runs.iterdir())
    latest = {}
    failures = []
    for directory in directories:
        if not directory.is_dir() or not (directory / "command.json").exists():
            continue
        command = json.loads((directory / "command.json").read_text())
        if command.get("returncode") != 0:
            log = (directory / "run.log").read_text()
            failures.append({"run_path": str(directory),
                             "returncode": command.get("returncode"),
                             "reason": "MPI invalid tag from too many 8^3 MeshBlocks"
                             if "Invalid tag" in log else "see run.log"})
            print("SKIP FAILED", directory, failures[-1]["reason"])
            continue
        m = re.fullmatch(r"([ABCD])_n(32|64|128)_(uniform|smr_on|smr_off)(?:_v[234]|_b16(?:_v2)?)?", directory.name)
        if m:
            key = (m[1], m[2], m[3], "b16" if m[1] == "D" and "_b16" in directory.name else "default")
            if key not in latest or directory.name > latest[key].name:
                latest[key] = directory
    for directory in sorted(latest.values()):
        row, reg, flux = analyze_run(directory)
        rows.append(row)
        regional.extend(reg)
        subfaces.extend(flux)
        print(row["case"], row["root_nx"], row["kind"],
              f"L1={row['L1']:.8g}", f"face={row['max_face_mismatch']}")
    write_csv(a.out / "summary.csv", rows)
    write_csv(a.out / "regional_errors.csv", regional)
    write_csv(a.out / "caseB_subface_flux.csv", subfaces)
    write_csv(a.out / "failed_runs.csv", failures)
    orders = []
    for case in MASK:
        for kind in ("uniform", "smr_on", "smr_off"):
            selected = {}
            for row in rows:
                if row["case"] != case or row["kind"] != kind:
                    continue
                n = row["root_nx"]
                if n not in selected or (case == "D" and row["meshblock_size"] == 16):
                    selected[n] = row
            for n1, n2 in ((32, 64), (64, 128), (32, 128)):
                if n1 in selected and n2 in selected:
                    orders.append({"case": case, "kind": kind,
                                   "root_nx_1": n1, "root_nx_2": n2,
                                   "finest_nx_1": 2*n1, "finest_nx_2": 2*n2,
                                   "observed_L1_order": math.log(
                                       selected[n1]["L1"]/selected[n2]["L1"]
                                   )/math.log(n2/n1),
                                   "meshblock_size_1": selected[n1]["meshblock_size"],
                                   "meshblock_size_2": selected[n2]["meshblock_size"]})
    write_csv(a.out / "orders.csv", orders)


if __name__ == "__main__":
    main()
