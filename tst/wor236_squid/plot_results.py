#!/usr/bin/env python3
"""Median and IQR charts for completed WOR-236 runs only."""
import argparse
import csv
import math
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def quantile(xs, q):
    ys = sorted(xs)
    if not ys:
        return float("nan")
    i = (len(ys)-1)*q
    lo = math.floor(i)
    return ys[lo] + (ys[math.ceil(i)]-ys[lo])*(i-lo)


def values(rows, key):
    return [float(r[key]) for r in rows if r.get(key) not in (None, "", "nan")]


def plot_main(rows, output):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    cases = "ABCG"
    for i, case in enumerate(cases):
        group = [r for r in rows if r["family"] == "main_abcg" and r["case"] == case
                 and r["status"] == "completed" and int(r["timed_steps"]) == 90]
        xs = values(group, "rank0_step_s")
        if not xs:
            continue
        med = quantile(xs, .5)
        ax.errorbar(i, med, yerr=[[med-quantile(xs, .25)], [quantile(xs, .75)-med]],
                    fmt="o", capsize=5, color="black")
        ax.annotate(f"n={len(xs)}", (i, med), xytext=(4, 5), textcoords="offset points", fontsize=8)
        phase_keys = ["explicit_integrator", "fld_solve", "fld_prepare", "fld_sync", "fld_finish", "other"]
        phase_colors = ["#4575b4", "#d73027", "#fdae61", "#fee090", "#abd9e9", "#aaaaaa"]
        bottom = 0
        for phase, color in zip(phase_keys, phase_colors):
            height = quantile(values(group, phase + "_s_per_step"), .5)
            ax2.bar(i, height, bottom=bottom, color=color, label=phase if i == 0 else None)
            bottom += height
    ax.axhline(0.2924789238397213, color="gray", linestyle="--", linewidth=1,
               label="WOR-229 MHD-only median")
    ax.set_xticks(range(4), cases)
    ax.set_ylabel("Complete step (s), median ± IQR")
    ax.set_ylim(0, 1.85)
    ax.legend(fontsize=8)
    ax2.set_xticks(range(4), cases)
    ax2.set_ylabel("Median phase time (s/step)")
    ax2.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(output, dpi=180)


def plot_dt(rows, output):
    fig, (ax, status_ax) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 1]},
                                        constrained_layout=True)
    colors = {"mg4": "#d73027", "bj4": "#4575b4", "mg8": "#a50026", "bj8": "#313695", "fj4": "#66bd63"}
    for tag in colors:
        group = [r for r in rows if r["family"] in ("dt_screens", "dt_low")
                 and r["case"].endswith("_" + tag)]
        points = []
        for r in group:
            if r["status"] == "completed" and int(r["timed_steps"]) == 3:
                points.append((float(r["dt"]), float(r["compute_step_excluding_output_s"])))
        if points:
            points.sort()
            ax.plot(*zip(*points), marker="o", color=colors[tag], label=f"{tag} (converged)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel("Compute step excluding output (s), 3 timed steps")
    ax.legend(fontsize=8)
    tags = list(colors)
    for j, tag in enumerate(tags):
        for r in rows:
            if r["family"] not in ("dt_screens", "dt_low") or not r["case"].endswith("_" + tag):
                continue
            dt = float(r["dt"]) if r.get("dt") not in ("", "nan") else float(r["case"].split("_")[1])
            status_ax.scatter(dt, j, marker="s", s=85,
                              color="#1a9850" if r["status"] == "completed" else "#d73027")
    status_ax.set_yticks(range(len(tags)), tags)
    status_ax.set_xlabel("Fixed time step")
    status_ax.set_ylabel("status")
    status_ax.set_ylim(-.7, len(tags)-.3)
    status_ax.grid(axis="x", alpha=.25)
    status_ax.text(.98, .93, "green: completed    red: failed", transform=status_ax.transAxes,
                   fontsize=8, ha="right", va="top")
    fig.savefig(output, dpi=180)


def plot_crossover(rows, output):
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for tag, color in (("mg4", "#d73027"), ("bj4", "#4575b4")):
        points = []
        for dt in (1e-11, 1e-10, 1e-9):
            group = [r for r in rows if r["family"] == "dt_crossover"
                     and r["case"] == f"dt_{dt:.0e}_{tag}"
                     and r["status"] == "completed" and int(r["timed_steps"]) == 30]
            xs = values(group, "rank0_step_s")
            if xs:
                med = quantile(xs, .5)
                ax.errorbar(dt, med,
                            yerr=[[med-quantile(xs, .25)], [quantile(xs, .75)-med]],
                            fmt="o", capsize=4, color=color)
                points.append((dt, med))
                ax.annotate(f"n={len(xs)}", (dt, med), xytext=(5, 5),
                            textcoords="offset points", fontsize=8)
        if points:
            points.sort()
            ax.plot(*zip(*points), color=color, label=tag)
    ax.set_xscale("log")
    ax.set_xlabel("Fixed time step")
    ax.set_ylabel("Complete step (s), median ± IQR")
    ax.set_ylim(0, 2.3)
    ax.legend(title="linear tolerance 1e-4")
    fig.savefig(output, dpi=180)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("summary_csv")
    p.add_argument("output_prefix")
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.summary_csv)))
    plot_main(rows, a.output_prefix + "_main.png")
    plot_dt(rows, a.output_prefix + "_dt.png")
    plot_crossover(rows, a.output_prefix + "_crossover.png")


if __name__ == "__main__":
    main()
