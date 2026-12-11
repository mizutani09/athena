#!/usr/bin/env python3
"""Analyze periodic integer Fourier modes with x/y/z fixed SMR slabs."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re

import h5py
import numpy as np

from analyze_oblique import D_COEFF

FACES = (.25, .75)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fields(line):
    return dict(re.findall(r"(\w+)=([\w.+-]+)", line))


def exact(edges, mode, lengths, decay):
    widths = [np.diff(e) for e in edges]
    centers = [(.5*(e[1:]+e[:-1])) for e in edges]
    shape = ((1, 1, -1), (1, -1, 1), (-1, 1, 1))
    phase = 0.
    average = 1.
    for axis, number in enumerate(mode):
        if number:
            phase = phase + 2*math.pi*number/lengths[axis]*centers[axis].reshape(shape[axis])
            average = average * np.sinc(number*widths[axis]/lengths[axis]).reshape(shape[axis])
    return 1+.05*decay*average*np.cos(phase), widths, centers


def parse_run(directory, metadata):
    mode = tuple(int(x) for x in metadata["mode"])
    lengths = tuple(float(x) for x in metadata.get("lengths",(1.,1.,1.)))
    normal = int(metadata["slab_normal"])-1
    n = int(metadata["root_n"])
    kind = metadata["kind"]
    block = int(metadata["meshblock_size"])
    hist = np.atleast_2d(np.loadtxt(next(directory.glob("*.hst")), comments="#"))
    times = hist[:, 0]
    if len(times) != 13 or abs(times[-1]-.003)>1e-12:
        raise ValueError(f"wrong timestep count/final time: {directory} {times}")
    dt = np.diff(times)
    if not np.allclose(dt, .00025, atol=1e-13):
        raise ValueError(f"wrong timestep sequence: {directory} {dt}")
    rate = D_COEFF*(2*math.pi)**2*sum((v/l)**2 for v,l in zip(mode,lengths))
    decay = float(np.prod(1/(1+rate*dt)))
    hdfs = sorted(directory.glob("*.fields.*.athdf"))
    if len(hdfs) != 2:
        raise ValueError(f"expected initial/final HDF: {directory} {hdfs}")
    total = {key: [0., 0., 0., 0.] for key in
             ("global", "coarse", "fine", "interface_band")}
    levels = {}
    min_er = math.inf
    initial_max = 0.
    for snapshot, is_initial in ((hdfs[0], True), (hdfs[1], False)):
        with h5py.File(snapshot) as h:
            if h["user_out_var"].dtype != np.dtype("float64"):
                raise ValueError(f"not double HDF: {snapshot}")
            names = [x.decode() if isinstance(x, bytes) else x
                     for x in h.attrs["VariableNames"]]
            idx = names.index("Er")
            if abs(float(h.attrs["Time"])-(0. if is_initial else .003))>1e-12:
                raise ValueError(f"unexpected snapshot time: {snapshot}")
            for b in range(len(h["Levels"])):
                edges = [np.asarray(h[f"x{axis}f"][b], dtype=float)
                         for axis in (1, 2, 3)]
                reference, widths, centers = exact(edges, mode, lengths,
                                                    1. if is_initial else decay)
                values = np.asarray(h["user_out_var"][idx, b], dtype=float)
                delta = values-reference
                if is_initial:
                    initial_max = max(initial_max, float(np.max(abs(delta))))
                    continue
                levels[int(h["Levels"][b])] = levels.get(int(h["Levels"][b]),0)+1
                min_er = min(min_er, float(values.min()))
                volume = widths[2][:,None,None]*widths[1][None,:,None]*widths[0][None,None,:]
                center_normal = centers[normal]
                left,right=.25*lengths[normal],.75*lengths[normal]
                masks = {
                    "global": np.ones_like(center_normal,dtype=bool),
                    "coarse": (center_normal<left)|(center_normal>right),
                    "fine": (center_normal>left)&(center_normal<right),
                    "interface_band": (abs(center_normal-left)<=2/n)
                                      |(abs(center_normal-right)<=2/n),
                }
                # HDF uses z,y,x axis order. Broadcast the 1-D region mask.
                mask_shape = ((1,1,-1),(1,-1,1),(-1,1,1))[normal]
                for region, mask in masks.items():
                    selected = np.broadcast_to(mask.reshape(mask_shape),delta.shape)
                    v = volume[selected]
                    e = delta[selected]
                    if not e.size:
                        continue
                    total[region][0] += float(np.sum(abs(e)*v))
                    total[region][1] += float(np.sum(e*e*v))
                    total[region][2] += float(np.sum(v))
                    total[region][3] = max(total[region][3],float(np.max(abs(e))))
    mpi = sorted(directory.glob("mpi-*.log"))
    log = "\n".join(p.read_text() for p in mpi) if mpi else (directory/"run.log").read_text()
    statuses = [fields(line) for line in log.splitlines() if line.startswith("[NR] status=")]
    if any(s.get("status") not in ("dt_zero_initialization", "converged") for s in statuses):
        raise ValueError(f"Newton failure: {directory}")
    newton = [s for s in statuses if s.get("status")=="converged"
              and "final_l2" in s and "iterations" in s]
    fgmres = [fields(line) for line in log.splitlines()
              if line.startswith("[LINEAR_FGMRES]")]
    fgmres = [s for s in fgmres if "iterations" in s and "relative_residual" in s]
    expected_linear_solves=sum(int(s["iterations"]) for s in newton)
    if len(newton)!=12 or len(fgmres)!=expected_linear_solves:
        raise ValueError(f"incomplete solver logs: {directory} {len(newton)} {len(fgmres)}")
    if "[NR_TANGENTIAL_FULL_RETRY]" in log or "[NR_TANGENTIAL_DIRECTION_REJECTED]" in log:
        raise ValueError(f"unexpected tangential retry: {directory}")
    cfg = next((fields(line) for line in log.splitlines()
                if line.startswith("[NRFLD_CONSERVATIVE_CONFIG]")), {})
    if kind != "uniform" and cfg.get("tangential_reconstruction") != (
            "1" if kind=="smr_on" else "0"):
        raise ValueError(f"wrong reconstruction setting: {directory} {cfg}")
    if min_er <= 0:
        raise ValueError(f"radiation positivity lost: {directory}")
    patch = {}
    subfaces = []
    face_files = sorted(directory.glob("face_rank_*.log"))
    lines = (line for path in face_files for line in path.read_text().splitlines())
    for line in lines:
        if line.startswith("[NR_INTERFACE_LEDGER]"):
            f = fields(line)
            lo = [float(f[f"x{a}min"]) for a in (1,2,3)]
            hi = [float(f[f"x{a}max"]) for a in (1,2,3)]
            tangent = [a for a in range(3) if a != normal]
            ij = tuple(int(math.floor(lo[a]/(block/n)+1e-9)) for a in tangent)
            for face in (f*lengths[normal] for f in FACES):
                key = (int(f["cycle"]),face,*ij)
                group = patch.setdefault(key,[0.,0.,float(f["dt"])])
                if abs(hi[normal]-face)<1e-12:
                    group[0] += float(f["xyz"[normal]+"plus_delta"])
                if abs(lo[normal]-face)<1e-12:
                    group[1] += float(f["xyz"[normal]+"minus_delta"])
        elif line.startswith("[NR_SUBFACE_FLUX]"):
            f = fields(line)
            if int(f.get("axis",0)) != normal+1:
                continue
            subfaces.append({"run_name":directory.name,"mode":str(mode),
                             "slab_normal":normal+1,"root_n":n,"kind":kind,
                             "cycle":int(f["cycle"]),
                             "x":float(f["x"]),"y":float(f["y"]),"z":float(f["z"]),
                             "area":float(f["area"]),"inward_flux":float(f["inward_flux"])})
    physical_scale = D_COEFF*.05*2*math.pi*math.sqrt(sum((v/l)**2 for v,l in zip(mode,lengths)))
    if kind != "uniform" and not patch:
        raise ValueError(f"missing interface ledger: {directory}")
    mismatch = max((abs(a+b)/(dt*(block/n)**2*physical_scale)
                    for a,b,dt in patch.values()),default=0.)
    flux_mean = (sum(abs(f["inward_flux"])*f["area"] for f in subfaces)
                 /sum(f["area"] for f in subfaces)/physical_scale) if subfaces else ""
    flux_max = max((abs(f["inward_flux"])/physical_scale for f in subfaces),default="")
    global_l1 = total["global"][0]/total["global"][2]
    row = {"run_name":directory.name,"mode":str(mode),
           "mode_n1":mode[0],"mode_n2":mode[1],"mode_n3":mode[2],
           "length1":lengths[0],"length2":lengths[1],"length3":lengths[2],
           "slab_normal":normal+1,"root_n":n,"finest_n":2*n,"kind":kind,
           "meshblock_size":block,"coarse_blocks":levels.get(0,0),
           "fine_blocks":levels.get(1,0),"L1":global_l1,
           "L2":math.sqrt(total["global"][1]/total["global"][2]),
           "Linf":total["global"][3],"initial_max_error":initial_max,
           "min_Er":min_er,
           "max_energy_relative_drift":float(np.max(abs(hist[:,11]-hist[0,11]))/abs(hist[0,11])),
           "newton_solves":len(newton),
           "max_newton_iterations":max(int(s["iterations"]) for s in newton),
           "max_nonlinear_l2":max(float(s["final_l2"]) for s in newton),
           "fgmres_solves":len(fgmres),
           "fgmres_total_iterations":sum(int(s["iterations"]) for s in fgmres),
           "max_fgmres_relative_residual":max(float(s["relative_residual"]) for s in fgmres),
           "max_patch_mismatch_over_DAk":mismatch if kind!="uniform" else "",
           "subface_abs_mean_over_DAk":flux_mean,"subface_max_over_DAk":flux_max,
           "wall_seconds":metadata["wall_seconds"],"binary_sha256":metadata["binary_sha256"],
           "input_sha256":metadata["input_sha256"],"source_commit":metadata["source_commit"],
           "source_tree":metadata["source_tree"],"run_path":str(directory)}
    regional = []
    for region,(absolute,squared,volume,linf) in total.items():
        regional.append({"run_name":directory.name,"mode":str(mode),
                         "slab_normal":normal+1,"root_n":n,"kind":kind,
                         "region":region,"volume_fraction":volume/total["global"][2],
                         "regional_L1":absolute/volume,
                         "regional_L2":math.sqrt(squared/volume),
                         "regional_Linf":linf,
                         "contribution_to_global_L1":absolute/total["global"][2],
                         "fraction_of_global_L1":absolute/total["global"][0],
                         "interface_halfwidth":2/n if region=="interface_band" else ""})
    return row, regional, subfaces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs",type=Path,action="append",required=True,
                        help="run root; repeat for local and archived XD runs")
    parser.add_argument("--max-root-n",type=int,
                        help="exclude finer pilot runs when finalizing a complete matrix")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    chosen = {}
    failures = []
    for command in sorted(command for root in args.runs
                          for command in root.glob("**/command.json")):
        directory = command.parent
        info = json.loads(command.read_text())
        if info.get("tlim") != .003:
            continue
        if args.max_root_n is not None and info["root_n"] > args.max_root_n:
            continue
        if info["returncode"] != 0:
            failures.append({"run_path":str(directory),"returncode":info["returncode"],
                             "reason":"see run.log"})
            continue
        key = (tuple(info["mode"]),tuple(info.get("lengths",(1.,1.,1.))),
               info["slab_normal"],info["root_n"],
               info["kind"],info["meshblock_size"])
        # Prefer the corrected box-length-encoded run name over a retained
        # early pilot with an ambiguous name when both solve the same case.
        priority=lambda d: ("_l" in d.name,d.name)
        if key not in chosen or priority(directory) > priority(chosen[key]):
            chosen[key] = directory
    rows, regions, subfaces = [], [], []
    for directory in sorted(chosen.values()):
        info = json.loads((directory/"command.json").read_text())
        row, reg, flux = parse_run(directory,info)
        rows.append(row); regions.extend(reg); subfaces.extend(flux)
        print(directory.name,f"L1={row['L1']:.6e}",
              f"face={row['max_patch_mismatch_over_DAk']}")
    write_csv(args.out/"summary.csv",rows)
    write_csv(args.out/"regional_errors.csv",regions)
    write_csv(args.out/"subface_flux.csv",subfaces)
    write_csv(args.out/"failed_runs.csv",failures)


if __name__ == "__main__":
    main()
