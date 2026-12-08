#!/usr/bin/env python3
"""Fixed-code cosine diffusion convergence across a static coarse/fine face.

The analytic reference is the exact cell average of a periodic cosine mode,
decayed with the continuum spatial eigenvalue and the *measured* BE steps.
The uniform control has the same finest cell size as the AMR calculation.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_text(source, name, n, amr):
    text = source.replace("problem_id = nrfld_diff_amr_interface",
                          f"problem_id = {name}")
    text = text.replace("file_type = hst",
                        "file_type = hst\ndata_format = %.16e")
    text = text.replace("<time>",
                        "<output2>\nfile_type = hdf5\nvariable = uov\n"
                        "id = fields\ndcycle = 1\n\n<time>")
    text = text.replace("fas             = false",
                        "fas             = false\nlinear_solver = fgmres\n"
                        "fgmres_threshold = 1e-10")
    text = text.replace("diagnostic_verbosity = 1",
                        "diagnostic_verbosity = 0")
    text = text.replace("density_high   = 1.15", "density_high   = 1.0")
    text = text.replace("exact_cosine_mode = false", "exact_cosine_mode = true")
    text = text.replace("erad_amplitude  = 0.1", "erad_amplitude  = 0.05")
    text = text.replace("const_opacity             = 0.4",
                        "const_opacity             = 4.0")
    text = text.replace("nlim       = 4", "nlim       = 1000")
    text = text.replace("tlim       = 1.0e60", "tlim       = 0.003")
    text = text.replace("cfl_number = 0.3", "cfl_number = 1.0")
    text = text.replace("refinement = static",
                        "refinement = static" if amr else "refinement = none")
    text = text.replace("nx1        = 32", f"nx1        = {n if amr else 2*n}")
    text = text.replace("nx2        = 8", f"nx2        = {8 if amr else 16}")
    text = text.replace("nx3        = 8", f"nx3        = {8 if amr else 16}")
    text = text.replace("x2max      = 0.25", f"x2max      = {8/n:.17g}")
    text = text.replace("x3max      = 0.25", f"x3max      = {8/n:.17g}")
    text = text.replace("x2max = 0.25", f"x2max = {8/n:.17g}")
    text = text.replace("x3max = 0.25", f"x3max = {8/n:.17g}")
    return text


def snapshot(path, decay, n):
    wave = 2 * math.pi
    error_sum = volume_sum = integral = 0.0
    interface_error_sum = interface_volume = 0.0
    err_max = 0.0
    min_er = math.inf
    lines = []
    with h5py.File(path) as h:
        if h["user_out_var"].dtype != np.float64:
            raise RuntimeError("snapshot must be double precision")
        names = [v.decode() if isinstance(v, bytes) else v
                 for v in h.attrs["VariableNames"]]
        field = h["user_out_var"]
        index = names.index("Er")
        for block in range(len(h["Levels"])):
            xedges, yedges, zedges = (h[f"x{j}f"][block]
                                        for j in (1, 2, 3))
            x = .5 * (xedges[1:] + xedges[:-1])
            dx = np.diff(xedges)
            exact = 1.0 + .05 * decay * np.sinc(wave * dx / (2 * math.pi)) * np.cos(wave * x)
            values = np.asarray(field[index, block], dtype=float)
            vol = np.diff(zedges)[:, None, None] * np.diff(yedges)[None, :, None] * dx[None, None, :]
            err = values - exact[None, None, :]
            near = (np.abs(x - .25) <= 2 / n) | (np.abs(x - .75) <= 2 / n)
            error_sum += float(np.sum(np.abs(err) * vol))
            volume_sum += float(np.sum(vol))
            integral += float(np.sum(values * vol))
            interface_error_sum += float(np.sum(np.abs(err[:, :, near]) * vol[:, :, near]))
            interface_volume += float(np.sum(vol[:, :, near]))
            err_max = max(err_max, float(np.max(np.abs(err))))
            min_er = min(min_er, float(np.min(values)))
            if np.any(near):
                for ix in np.where(near)[0]:
                    lines.append((float(x[ix]), int(h["Levels"][block]),
                                  float(np.mean(err[:, :, ix])),
                                  float(np.max(np.abs(err[:, :, ix])))))
        return {"time": float(h.attrs["Time"]),
                "cycle": int(h.attrs["NumCycles"]),
                "blocks": len(h["Levels"]),
                "l1": error_sum / volume_sum,
                "linf": err_max,
                "interface_l1": interface_error_sum / interface_volume,
                "integral": integral,
                "min_er": min_er}, lines


def interface_flux_mismatch(log):
    groups = {}
    for line in log.splitlines():
        if not line.startswith("[NR_INTERFACE_LEDGER]"):
            continue
        d = dict(re.findall(r"(\w+)=([\d.eE+-]+)", line))
        key = (int(d["cycle"]), int(d["stage"]))
        for face in (.25, .75):
            q = groups.setdefault((key, face), [])
            if abs(float(d["x1min"]) - face) < 1e-12:
                q.append(float(d["xminus_delta"]))
            if abs(float(d["x1max"]) - face) < 1e-12:
                q.append(float(d["xplus_delta"]))
    values = [abs(sum(q)) / sum(map(abs, q)) for q in groups.values()
              if sum(map(abs, q)) > 0]
    return max(values) if values else None, len(values)


def run(binary, source, root, n, amr):
    name = f"n{n}_{'amr' if amr else 'uniform'}"
    directory = root / name
    directory.mkdir()
    inp = directory / "input.used"
    inp.write_text(input_text(source, name, n, amr))
    command = [str(binary), "-i", str(inp), "-d", str(directory)]
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("ATHENA_NRFLD_"):
            env.pop(key)
    env["ATHENA_NRFLD_ENERGY_LEDGER"] = "1"
    if amr:
        env["ATHENA_NRFLD_INTERFACE_LEDGER"] = "1"
    result = subprocess.run(command, cwd=binary.parent.parent, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=900)
    (directory / "run.log").write_text(result.stdout)
    (directory / "command.json").write_text(json.dumps({
        "argv": command, "environment_overrides": {
            k: v for k, v in env.items() if k.startswith("ATHENA_NRFLD_")},
        "returncode": result.returncode}, indent=2) + "\n")
    if result.returncode or "Terminating on time limit" not in result.stdout:
        raise RuntimeError(f"run failed: {directory / 'run.log'}")
    statuses = re.findall(r"\[NR\] status=(\w+)", result.stdout)
    active_statuses = [s for s in statuses if s != "dt_zero_initialization"]
    if not active_statuses or any(s != "converged" for s in active_statuses):
        raise RuntimeError(f"Newton failure: {directory / 'run.log'}")
    paths = sorted(directory.glob("*.fields.*.athdf"))
    if len(paths) < 2:
        raise RuntimeError("missing HDF output")
    c_code = 2.99792458e10 / math.sqrt(1e7 / 1e-7)
    sigma = 4.0 * 4e10 * 1e-7
    mu = c_code / (3 * sigma) * (2 * math.pi)**2
    decay = 1.0
    previous = 0.0
    records = []
    for path in paths:
        with h5py.File(path) as h:
            t = float(h.attrs["Time"])
        if t > previous:
            decay /= 1 + mu * (t - previous)
        record, lines = snapshot(path, decay, n)
        records.append(record)
        previous = t
    mismatch, faces = interface_flux_mismatch(result.stdout) if amr else (None, 0)
    energy = [float(x) for x in re.findall(
        r"\[NR_ENERGY_LEDGER\].*diffusion_delta=([\d.eE+-]+)", result.stdout)]
    final = records[-1]
    if final["min_er"] <= 0 or abs(final["integral"] - records[0]["integral"]) > 1e-10:
        raise RuntimeError(f"positivity/conservation failed: {directory}")
    if mismatch is not None and mismatch > 1e-10:
        raise RuntimeError(f"interface flux mismatch {mismatch}: {directory}")
    with (directory / "interface_cells.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("x", "level", "mean_signed_error", "max_abs_error"))
        w.writerows(lines)
    return {"name": name, "n": n, "kind": "amr" if amr else "uniform",
            "input_sha256": sha256(inp), "steps": len(records) - 1,
            "newton_solves": len(active_statuses), "mu": mu, "initial": records[0],
            "final": final, "max_interface_flux_mismatch": mismatch,
            "interface_ledger_groups": faces,
            "sum_global_diffusion_ledger": sum(energy),
            "run_path": str(directory)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--source-input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    binary = a.binary.resolve()
    source = a.source_input.read_text()
    records = []
    for n in (32, 64, 128):
        for amr in (True, False):
            record = run(binary, source, a.out, n, amr)
            records.append(record)
            (a.out / "summary.json").write_text(json.dumps(records, indent=2) + "\n")
            print(record["name"], record["steps"], record["final"]["l1"], flush=True)
    with (a.out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("n", "kind", "steps", "l1", "linf", "interface_l1",
                    "energy_drift", "min_er", "max_face_mismatch"))
        for r in records:
            q = r["final"]
            w.writerow((r["n"], r["kind"], r["steps"], q["l1"], q["linf"],
                        q["interface_l1"], q["integral"]-r["initial"]["integral"],
                        q["min_er"], r["max_interface_flux_mismatch"]))
    for kind in ("amr", "uniform"):
        selected = [r for r in records if r["kind"] == kind]
        order = [math.log(selected[i]["final"]["l1"]/
                          selected[i+1]["final"]["l1"], 2) for i in (0, 1)]
        print(kind, "observed_orders", order)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for kind, marker in (("amr", "o"), ("uniform", "s")):
        selected = [r for r in records if r["kind"] == kind]
        ax.loglog([2*r["n"] for r in selected],
                  [r["final"]["l1"] for r in selected], marker=marker,
                  lw=1.2, label=kind)
    ax.set_xlabel("finest cells across x")
    ax.set_ylabel("volume-weighted L1 error in radiation energy")
    ax.grid(alpha=.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(a.out / "smooth_interface_convergence.pdf")
    (a.out / "manifest.json").write_text(json.dumps({
        "binary_sha256": sha256(binary),
        "source_input_sha256": sha256(a.source_input),
        "fixed_source_commit": "54494e9ee31c8abf87e2a7b9429748516383dd5d",
        "fixed_src_tree": "62db17d416cd7f2e733b134d95f939a7c33746cf",
        "build_flags": "--prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx; O3 double",
        "formula": "Er=1+0.05*cos(2*pi*x); D=c/(3*kappa*rho), kappa=4, rho=1; BE temporal factors from HDF times",
        "results": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
