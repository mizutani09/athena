#!/usr/bin/env python3
"""Compare completed 128x8x8 and 512x8x8 static/v1 frame differences."""
from __future__ import annotations

import argparse
import csv
import importlib.util
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ("plm", "ppm3f", "wenoz", "wenomz")
LABELS = ("PLM", "PPM (3f)", "WENO-Z", "WENO-MZ")
BASE = {"rho": 1.2, "Tgas": 1.0e7, "Erad": 7.5657e13}
FIELDS = ("rho", "Tgas", "Erad")


def style(path: Path):
    spec = importlib.util.spec_from_file_location("wor107_paper_style", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profiles128", type=Path)
    p.add_argument("metrics512", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--paper-root", type=Path,
                   default=Path("/home/kosuke/simulation/fld-paper-integrated-20261204"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    with args.profiles128.open() as stream:
        for row in csv.DictReader(stream):
            grouped[row["method"]].append(row)
    rows = []
    for method in METHODS:
        if len(grouped[method]) != 128:
            raise ValueError(f"{method}: expected 128 profile rows")
        result = {"method": method, "nx": 128}
        for field, unit in (("rho", "g_cm3"), ("Tgas", "K"),
                            ("Erad", "erg_cm3")):
            d = sum(abs(float(r[f"{field}_signed_difference_{unit}"]))
                    for r in grouped[method])
            ref = sum(abs(float(r[f"{field}_static_{unit}"])-BASE[field])
                      for r in grouped[method])
            result[f"{field}_l1"] = d/ref
        rows.append(result)
    with args.metrics512.open() as stream:
        fine = {r["method"]: r for r in csv.DictReader(stream)}
    for method in METHODS:
        rows.append({"method": method, "nx": 512,
                     **{f"{field}_l1": float(fine[method][f"{field}_l1"])
                        for field in FIELDS}})
    csvpath = args.out/"wor224_128_512_comparison.csv"
    with csvpath.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=["method","nx"]+
                         [f"{f}_l1" for f in FIELDS])
        w.writeheader();w.writerows(rows)
    paper=style(args.paper_root/"figs/wor107/replot.py")
    fig,axes=paper.fig_ax(1,3,figsize=(16,5.8))
    xx=np.arange(len(METHODS))
    for ax,field,title in zip(axes,FIELDS,
                              (r"$\rho$",r"$T_{\rm gas}$",r"$E_{\rm rad}$")):
        for nx,offset,color in ((128,-.18,"#5a84ad"),
                                (512,.18,"#178274")):
            vals=[next(r[f"{field}_l1"] for r in rows
                       if r["method"]==m and r["nx"]==nx) for m in METHODS]
            ax.bar(xx+offset,vals,width=.34,color=color,label=f"Nx={nx}")
        ax.set_yscale("log")
        ax.set_xticks(xx,LABELS,rotation=20,ha="right")
        ax.set_title(title,fontsize=18)
        paper.axes_style(ax,ylabel="Pulse-contrast relative $L_1$",
                         font_scale=.61)
        ax.set_ylim(1e-6,4e-3)
    axes[0].legend(fontsize=11,frameon=False)
    fig.suptitle("Static vs aligned moving pulse: joint grid and timestep refinement",
                 fontsize=18)
    fig.savefig(args.out/"wor224_128_512_comparison.pdf",
                metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(args.out/"wor224_128_512_comparison.png",dpi=180)
    plt.close(fig)
    for method in METHODS:
        coarse=next(r for r in rows if r["method"]==method and r["nx"]==128)
        fine=next(r for r in rows if r["method"]==method and r["nx"]==512)
        print(method, "Tgas L1 128/512",coarse["Tgas_l1"],
              fine["Tgas_l1"],"reduction",coarse["Tgas_l1"]/fine["Tgas_l1"])


if __name__=="__main__":
    main()
