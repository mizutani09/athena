#!/usr/bin/env python3
"""Validate and compare staged 512x8x8 static/v1 WOR-224 pulse runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "tst/nrfld_validation/wor221_226_20261209"))
from wor224_analyze_pulse import A_RAD, RHO0, T0, TIME_UNIT, integrals, read, records

METHODS = ("plm", "ppm3f", "wenoz", "wenomz")
LABELS = {"plm": "PLM", "ppm3f": "PPM (3f)", "wenoz": "WENO-Z",
          "wenomz": "WENO-MZ"}
COLORS = {"plm": "#333333", "ppm3f": "#d95f02", "wenoz": "#1b9e77",
          "wenomz": "#7570b3"}
BASELINES = {"rho": RHO0, "Tgas": T0, "Erad": A_RAD*T0**4}
FIELDS = ("rho", "Tgas", "Erad")
TLIM = 906.75278


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def paper_style(path: Path):
    spec = importlib.util.spec_from_file_location("wor107_paper_style", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_case(root: Path, label: str):
    case = root / label
    if not (case / "complete.txt").is_file():
        raise ValueError(f"{label}: incomplete")
    stages = sorted(case.glob("stage_*"), key=lambda p: int(p.name.split("_")[-1]))
    if not stages or [int(p.name.split("_")[-1]) for p in stages] != list(range(len(stages))):
        raise ValueError(f"{label}: missing stage")
    hdf = []
    linear = []
    accepted = []
    stage_details = []
    binary_hashes = set()
    for index, stage in enumerate(stages):
        text = (stage / "stdout.log").read_text(errors="replace")
        error = (stage / "stderr.log").read_text(errors="replace")
        if any(marker in text + error for marker in
               ("FATAL ERROR", "Segmentation fault", "accepted_relaxed",
                "backtracking_exhausted")):
            raise ValueError(f"{label}: fatal marker in {stage}")
        expected = ("Terminating on time limit" if index == len(stages)-1
                    else "Terminating on wall-time limit")
        if expected not in text:
            raise ValueError(f"{label}: unexpected stage termination in {stage}")
        hashes = (stage / "input_binary.sha256").read_text().splitlines()
        binary_hashes.add(hashes[0].split()[0])
        l = records(text, "[LINEAR_FGMRES]")
        n = [r for r in records(text, "[NR] status=")
             if r.get("stage") == "0" and r.get("status") in
             ("converged", "accepted_backward_retry")]
        if not l or not n:
            raise ValueError(f"{label}: missing linear/Newton records in {stage}")
        if any(float(r["relative_residual"]) > float(r["target"])*(1+1e-12)
               or r.get("inexact_accept") == "1" for r in l):
            raise ValueError(f"{label}: linear solve not strictly converged")
        if any(float(r["final_max"]) > 1e-8 for r in n):
            raise ValueError(f"{label}: Newton residual exceeds 1e-8")
        linear.extend(l)
        accepted.extend(n)
        hdf.extend(stage.glob("*.uov_x_final.*.athdf"))
        rank0 = stage / "resources_rank0.txt"
        stage_details.append({
            "stage": index,
            "slurm_job_id": re.search(r"JobId=(\d+)",
                                       (stage/"slurm_job.txt").read_text()).group(1),
            "accepted_steps": len(n),
            "rank0_resource": rank0.read_text().strip() if rank0.exists() else "",
        })
        if index:
            previous_sha = (stages[index-1]/"restart_output.sha256").read_text().split()[0]
            incoming_sha = (stage/"restart_input.sha256").read_text().split()[0]
            if previous_sha != incoming_sha:
                raise ValueError(f"{label}: restart hash discontinuity at {stage}")
    if len(binary_hashes) != 1:
        raise ValueError(f"{label}: multiple binary hashes")
    if len(hdf) < 2:
        raise ValueError(f"{label}: missing initial/final HDF")
    samples = [(read(path), path) for path in hdf]
    samples.sort(key=lambda item: item[0][2])
    initial, first_path = samples[0]
    final, last_path = samples[-1]
    x0, u0, t0, c0 = initial
    x, u, t, cycles = final
    if t0 != 0 or c0 != 0 or not np.array_equal(x0, x):
        raise ValueError(f"{label}: bad initial HDF")
    if not math.isclose(t, TLIM, rel_tol=1e-11, abs_tol=1e-9):
        raise ValueError(f"{label}: physical tlim not reached: {t}")
    if len(x) != 512 or u["rho"].shape != (8, 8, 512):
        raise ValueError(f"{label}: unexpected mesh size")
    for field in ("rho", "Pgas", "Erad", "Tgas"):
        if not np.isfinite(u[field]).all() or u[field].min() <= 0:
            raise ValueError(f"{label}: non-positive/non-finite {field}")
    if len(accepted) != cycles or [int(r["cycle"]) for r in accepted] != list(range(cycles)):
        raise ValueError(f"{label}: accepted steps {len(accepted)} != HDF cycles {cycles}")
    dx = 1024/len(x)
    mass0, energy0 = integrals(u0, dx)
    mass, energy = integrals(u, dx)
    return {
        "x": x, "initial": u0, "final": u, "time_code": t, "cycles": cycles,
        "profile": {f: u[f].mean(axis=(0,1)) for f in
                    ("rho","Tgas","Erad","vel1")},
        "mass_drift": (mass-mass0)/mass0,
        "energy_drift": (energy-energy0)/energy0,
        "max_linear_residual": max(float(r["relative_residual"]) for r in linear),
        "max_newton_residual": max(float(r["final_max"]) for r in accepted),
        "fgmres_iterations": sum(int(r["iterations"]) for r in linear),
        "max_newton_iterations": max(int(r["iterations"]) for r in accepted),
        "backward_retry_count": sum(r["status"] == "accepted_backward_retry"
                                    for r in accepted),
        "transverse_relative_spread": {
            f: float(np.max(u[f].max(axis=(0,1))-u[f].min(axis=(0,1))) /
                     np.max(np.abs(u[f]))) for f in FIELDS
        },
        "binary_sha256": next(iter(binary_hashes)),
        "initial_hdf": str(first_path), "final_hdf": str(last_path),
        "initial_hdf_sha256": sha(first_path), "final_hdf_sha256": sha(last_path),
        "stages": stage_details,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--paper-root", type=Path,
                   default=Path("/home/kosuke/simulation/fld-paper-integrated-20261204"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = {}
    summary = {}
    binary_hashes = set()
    profiles = {}
    for method in METHODS:
        static = load_case(args.runs, f"static_{method}")
        moving = load_case(args.runs, f"v1_moving_{method}")
        if static["time_code"] != moving["time_code"] or not np.array_equal(
                static["x"], moving["x"]):
            raise ValueError(f"{method}: time/grid mismatch")
        for field in FIELDS:
            if not np.allclose(static["initial"][field],
                               moving["initial"][field], rtol=1e-14, atol=0):
                raise ValueError(f"{method}: initial {field} mismatch")
        if np.max(np.abs(moving["initial"]["vel1"]-static["initial"]["vel1"]-1e6)) > 1e-7:
            raise ValueError(f"{method}: velocity boost mismatch")
        x = static["x"]
        shift = 1e6*static["time_code"]*TIME_UNIT
        aligned = {field: np.interp(x+shift, np.r_[x-1024,x,x+1024],
                                    np.tile(moving["profile"][field],3))
                   for field in ("rho","Tgas","Erad","vel1")}
        aligned["vel1"] -= 1e6
        metrics = {}
        for field in FIELDS:
            ref = static["profile"][field]
            diff = aligned[field]-ref
            metrics[field] = {
                "pulse_contrast_l1": float(np.sum(np.abs(diff)) /
                                           np.sum(np.abs(ref-BASELINES[field]))),
                "pointwise_mean_abs_percent": float(np.mean(100*np.abs(diff)/ref)),
                "pointwise_max_abs_percent": float(np.max(100*np.abs(diff)/ref)),
            }
        metrics["vel1_max_abs_cm_s"] = float(np.max(np.abs(
            aligned["vel1"]-static["profile"]["vel1"])))
        summary[method] = {
            "static": {k:v for k,v in static.items()
                       if k not in ("x","initial","final","profile")},
            "moving": {k:v for k,v in moving.items()
                       if k not in ("x","initial","final","profile")},
            "shift_cm": shift, "metrics": metrics,
        }
        binary_hashes.update((static["binary_sha256"], moving["binary_sha256"]))
        profiles[method] = (static["profile"],aligned)
        data[method] = (static,moving)
    if len(binary_hashes) != 1:
        raise ValueError("methods used different binaries")
    with (args.out/"wor224_512x8x8_profiles.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["method","x_cm"]+[f"{field}_{kind}" for field in FIELDS
                    for kind in ("static","moving_aligned","difference")])
        x=data["plm"][0]["x"]
        for method in METHODS:
            static,aligned=profiles[method]
            for i,xx in enumerate(x):
                w.writerow([method,xx]+[a[i] for field in FIELDS
                           for a in (static[field],aligned[field],
                                     aligned[field]-static[field])])
    with (args.out/"wor224_512x8x8_metrics.csv").open("w",newline="") as f:
        fields=["method","rho_l1","Tgas_l1","Erad_l1",
                "Tgas_pointwise_mean_abs_percent","Tgas_pointwise_max_abs_percent",
                "static_mass_drift","moving_mass_drift","static_energy_drift",
                "moving_energy_drift","static_cycles","moving_cycles"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for method in METHODS:
            m=summary[method];v=m["metrics"]
            w.writerow(dict(method=method,rho_l1=v["rho"]["pulse_contrast_l1"],
              Tgas_l1=v["Tgas"]["pulse_contrast_l1"],
              Erad_l1=v["Erad"]["pulse_contrast_l1"],
              Tgas_pointwise_mean_abs_percent=v["Tgas"]["pointwise_mean_abs_percent"],
              Tgas_pointwise_max_abs_percent=v["Tgas"]["pointwise_max_abs_percent"],
              static_mass_drift=m["static"]["mass_drift"],
              moving_mass_drift=m["moving"]["mass_drift"],
              static_energy_drift=m["static"]["energy_drift"],
              moving_energy_drift=m["moving"]["energy_drift"],
              static_cycles=m["static"]["cycles"],moving_cycles=m["moving"]["cycles"]))
    style=paper_style(args.paper_root/"figs/wor107/replot.py")
    amplitude={field:float(np.max(np.abs(data["plm"][0]["initial"][field]-
                                            BASELINES[field]))) for field in FIELDS}
    fig,axes=style.fig_ax(2,2,figsize=(13.8,9.7),sharex=True)
    for method in METHODS:
        static,aligned=profiles[method];color=COLORS[method]
        axes[0,0].plot(x,(static["Tgas"]-T0)/amplitude["Tgas"],
                       color=color,lw=2,label=LABELS[method])
        axes[0,0].plot(x,(aligned["Tgas"]-T0)/amplitude["Tgas"],
                       color=color,lw=1.5,ls="--",alpha=.75)
        for ax,field in ((axes[0,1],"Tgas"),(axes[1,0],"rho"),(axes[1,1],"Erad")):
            ax.plot(x,(aligned[field]-static[field])/amplitude[field],
                    color=color,lw=2,label=LABELS[method])
    titles=(("Temperature pulse","Signed temperature difference"),
            ("Signed density difference","Signed radiation-energy difference"))
    ylabels=((r"$(T_{\rm gas}-T_0)/A_T$",r"$\Delta T_{\rm gas}/A_T$"),
             (r"$\Delta\rho/A_\rho$",r"$\Delta E_{\rm rad}/A_E$"))
    for i,row in enumerate(axes):
        for j,ax in enumerate(row):
            ax.set_title(titles[i][j],fontsize=17)
            style.axes_style(ax,ylabel=ylabels[i][j],font_scale=.68)
            ax.set_xlim(-512,512)
            ax.set_xticks((-500,-250,0,250,500))
            if (i,j)!=(0,0):ax.axhline(0,color=".5",lw=1,zorder=0)
    for ax in axes[-1]:style.axes_style(ax,xlabel=r"$x$ [cm]",font_scale=.68)
    axes[0,0].legend(fontsize=11,frameon=False,ncol=2,loc="upper right")
    axes[0,1].legend(fontsize=11,frameon=False,ncol=2,loc="upper right")
    fig.suptitle("WOR-224: 512x8x8, four reconstruction methods",fontsize=18)
    fig.savefig(args.out/"wor224_512x8x8_spatial.pdf",
                metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(args.out/"wor224_512x8x8_spatial.png",dpi=180)
    plt.close(fig)
    summary["_provenance"]={
        "source_commit":"ab8b4fb244f2aa253872b7ded6ec707f6ab9d46e",
        "src_tree":"496ec9e92483946e26b319bac72d81449b4a1792",
        "binary_sha256":next(iter(binary_hashes)),
        "paper_style":str(args.paper_root/"figs/wor107/replot.py"),
        "normalization":"common initial static PLM pulse amplitude per field",
        "time_s":data["plm"][0]["time_code"]*TIME_UNIT,
    }
    (args.out/"wor224_512x8x8_summary.json").write_text(
        json.dumps(summary,indent=2)+"\n")
    print(json.dumps({m:summary[m]["metrics"] for m in METHODS},indent=2))


if __name__=="__main__":
    main()
