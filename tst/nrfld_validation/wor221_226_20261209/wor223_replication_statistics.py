#!/usr/bin/env python3
"""WOR-223: combine validated run CSVs and make a supplemental figure.

The accepted Figure 11 inputs and artwork are never written by this script.
Usage: python3 wor223_replication_statistics.py [additional validated-run CSV ...]
"""
import csv
import json
import math
import random
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "wor223_replication_results"
OUT.mkdir(exist_ok=True)
ADOPTED = OUT / "figure11_adopted_runs_90step.csv"
INITIAL = HERE / "wor223_weak_results" / "wor223_weak_runs_90step.csv"
PARTIAL = OUT / "wor223_weak_runs_90step.csv"
META = OUT / "slurm_metadata_20261211.psv"
if not META.exists():
    META = OUT / "slurm_metadata_20261210.psv"
VARIANTS = ("hd", "mhd", "mhd_fld")
LABELS = {"hd": "HD", "mhd": "MHD", "mhd_fld": "MHD+FLD"}
COLORS = {"hd": "#2676ad", "mhd": "#cd6a27", "mhd_fld": "#7c4d9a"}
FIELDNAMES = ["campaign", "nodes", "ranks", "variant", "repeat", "job_id", "status", "reason",
              "seconds_per_step", "zone_updates_s_rank", "peak_rss_mib_rank",
              "implicit_fraction_rank_mean", "newton_iterations", "fgmres_iterations",
              "mg_vcycles", "max_true_linear_residual", "max_nonlinear_l2",
              "max_nonlinear_max", "backup_events", "special_linear_accepts",
              "partition", "job_state", "job_start", "job_end", "allocated_nodes", "node_list",
              "active_node_list"]


def metadata():
    result = {}
    if META.exists():
        for line in META.read_text().splitlines():
            p = line.split("|")
            if len(p) >= 12:
                result[p[0]] = dict(partition=p[2], job_state=p[3], job_start=p[5],
                                    job_end=p[6], allocated_nodes=p[9], node_list=p[10])
    return result


def load_rows(extra):
    meta = metadata()
    paths = [(ADOPTED, "adopted"), (INITIAL, "extension"), (PARTIAL, "extension")]
    paths += [(Path(p), "extension") for p in extra]
    rows = {}
    for path, campaign in paths:
        if not path.exists():
            if path in (ADOPTED, INITIAL):
                raise FileNotFoundError(path)
            continue
        for item in csv.DictReader(path.open()):
            key = (item["job_id"], item["variant"], item["repeat"], item["nodes"])
            row = {f: item.get(f, "") for f in FIELDNAMES}
            row["campaign"] = campaign
            row.update(meta.get(item["job_id"], {}))
            receipt = OUT / f"wor223_weak_90step_n{item['nodes']}_{item['job_id']}" / "placement.txt"
            if receipt.exists():
                row["active_node_list"] = ",".join(line.split()[1] for line in receipt.read_text().splitlines())
            if key in rows:
                previous = rows[key]
                if (previous["status"], previous["seconds_per_step"]) != (row["status"], row["seconds_per_step"]):
                    raise ValueError(f"conflicting duplicate run: {key}")
                continue
            rows[key] = row
    return sorted(rows.values(), key=lambda r: (r["campaign"], int(r["nodes"]), r["variant"],
                                                  int(r["job_id"]), int(r["repeat"])))


def quantile(values, p):
    v = sorted(values)
    x = p * (len(v)-1)
    lo = math.floor(x)
    return v[lo] * (1-(x-lo)) + v[min(lo+1, len(v)-1)] * (x-lo)


def nested_medians(jobs, rng, draws=10000):
    """Resample allocations, then process runs within each chosen allocation."""
    ids = sorted(jobs)
    if len(ids) < 2:
        return None
    out = []
    for _ in range(draws):
        sample = []
        for job_id in rng.choices(ids, k=len(ids)):
            runs = jobs[job_id]
            sample.extend(rng.choices(runs, k=len(runs)))
        out.append(stats.median(sample))
    return out


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["status"] != "valid":
            continue
        cohort = "P-node sensitivity" if r["job_id"] == "361113" else r["campaign"]
        groups[(cohort, r["variant"], int(r["nodes"]))].append(r)
    baseline = {"adopted": "adopted", "extension": "extension"}
    rng = random.Random(20261210)
    result = []
    for (cohort, variant, nodes), group in sorted(groups.items()):
        values = [float(r["seconds_per_step"]) for r in group]
        jobs = defaultdict(list)
        for r in group:
            jobs[r["job_id"]].append(float(r["seconds_per_step"]))
        means = [stats.mean(v) for v in jobs.values()]
        within_num = sum(sum((v-stats.mean(a))**2 for v in a) for a in jobs.values())
        within_den = sum(len(a)-1 for a in jobs.values())
        within_sd = math.sqrt(within_num/within_den) if within_den else None
        cluster_draws = nested_medians(jobs, rng)
        cluster_ci = [quantile(cluster_draws, .025), quantile(cluster_draws, .975)] if cluster_draws else None
        ref = groups.get((baseline.get(cohort), variant, 1))
        efficiency = None
        eff_ci = None
        if ref and cohort != "P-node sensitivity":
            ref_values = [float(r["seconds_per_step"]) for r in ref]
            efficiency = stats.median(ref_values) / stats.median(values)
            if nodes == 1:
                eff_ci = [1., 1.]
            elif cluster_draws:
                ref_jobs = defaultdict(list)
                for r in ref:
                    ref_jobs[r["job_id"]].append(float(r["seconds_per_step"]))
                ref_draws = nested_medians(ref_jobs, rng)
                if ref_draws:
                    ratio = [a/b for a, b in zip(ref_draws, cluster_draws)]
                    eff_ci = [quantile(ratio, .025), quantile(ratio, .975)]
        result.append(dict(cohort=cohort, variant=variant, nodes=nodes, valid_runs=len(group),
                           allocations=len(jobs), job_ids=sorted(jobs),
                           seconds_per_step_median=stats.median(values),
                           seconds_per_step_mean=stats.mean(values),
                           seconds_per_step_sd=stats.stdev(values) if len(values)>1 else None,
                           seconds_per_step_min=min(values), seconds_per_step_max=max(values),
                           within_allocation_sd=within_sd,
                           between_allocation_mean_sd=stats.stdev(means) if len(means)>1 else None,
                           median_cluster_bootstrap95=cluster_ci,
                           weak_efficiency=efficiency, efficiency_cluster_bootstrap95=eff_ci,
                           peak_rss_mib_rank_max=max(float(r["peak_rss_mib_rank"]) for r in group),
                           implicit_fraction_median=stats.median(float(r["implicit_fraction_rank_mean"]) for r in group),
                           newton_per_step_range=[min(float(r["newton_iterations"])/90 for r in group),
                                                  max(float(r["newton_iterations"])/90 for r in group)],
                           fgmres_per_step_range=[min(float(r["fgmres_iterations"])/90 for r in group),
                                                   max(float(r["fgmres_iterations"])/90 for r in group)],
                           mg_vcycles_per_step_range=[min(float(r["mg_vcycles"])/90 for r in group),
                                                      max(float(r["mg_vcycles"])/90 for r in group)]))
    return result


def allocation_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "valid":
            cohort = "P-node sensitivity" if r["job_id"] == "361113" else r["campaign"]
            groups[(cohort, r["variant"], int(r["nodes"]), r["job_id"])].append(r)
    result = []
    for (cohort, variant, nodes, job_id), group in sorted(groups.items()):
        times = [float(r["seconds_per_step"]) for r in group]
        first = group[0]
        result.append(dict(cohort=cohort, variant=variant, nodes=nodes, job_id=job_id,
                           valid_runs=len(group), seconds_per_step_median=stats.median(times),
                           seconds_per_step_mean=stats.mean(times),
                           seconds_per_step_sd=stats.stdev(times) if len(times)>1 else None,
                           seconds_per_step_min=min(times), seconds_per_step_max=max(times),
                           implicit_fraction_median=stats.median(float(r["implicit_fraction_rank_mean"]) for r in group),
                           fgmres_per_step_min=min(float(r["fgmres_iterations"])/90 for r in group),
                           fgmres_per_step_max=max(float(r["fgmres_iterations"])/90 for r in group),
                           peak_rss_mib_rank_max=max(float(r["peak_rss_mib_rank"]) for r in group),
                           partition=first["partition"], job_start=first["job_start"],
                           job_end=first["job_end"], node_list=first["node_list"],
                           active_node_list=first["active_node_list"]))
    return result


def figure(summary, rows):
    fig, ax = plt.subplots(figsize=(7.4, 4.6), constrained_layout=True)
    for variant in VARIANTS:
        for cohort, marker, filled in (("adopted", "o", True), ("extension", "s", False)):
            points = [s for s in summary if s["variant"] == variant and s["cohort"] == cohort
                      and s["weak_efficiency"] is not None and (cohort != "extension" or s["nodes"] >= 50)]
            points.sort(key=lambda s: s["nodes"])
            if not points:
                continue
            x = [p["nodes"] for p in points]
            y = [100*p["weak_efficiency"] for p in points]
            ax.plot(x, y, linestyle="-" if cohort == "adopted" else "None", marker=marker,
                    color=COLORS[variant], markerfacecolor=COLORS[variant] if filled else "white",
                    markeredgewidth=1.7, linewidth=1.35,
                    label=f"{LABELS[variant]} ({'adopted 1–20' if filled else 'extension'})")
            for p in points:
                ci = p["efficiency_cluster_bootstrap95"]
                if ci and p["nodes"] != 1:
                    ax.errorbar(p["nodes"], 100*p["weak_efficiency"],
                                yerr=[[100*max(0, p["weak_efficiency"]-ci[0])],
                                      [100*max(0, ci[1]-p["weak_efficiency"])]],
                                fmt="none", capsize=2.5, color=COLORS[variant], linewidth=1)
    efficiencies = [100*s["weak_efficiency"] for s in summary if s["weak_efficiency"] is not None]
    efficiencies += [100*v for s in summary if s["efficiency_cluster_bootstrap95"]
                     for v in s["efficiency_cluster_bootstrap95"]]
    y_floor = max(0, min(60, math.floor(min(efficiencies)/10)*10-10))
    if not any(r["status"] == "valid" and r["nodes"] == "104" for r in rows):
        ax.text(104, y_floor+8, "104 pending", ha="right", va="center", color="0.4", fontsize=8)
    ax.set(xlabel="Active nodes (112 ranks per node)", ylabel="Weak scaling efficiency (%)",
           xlim=(-1, 109), ylim=(y_floor, max(104, math.ceil(max(efficiencies)/10)*10+5)))
    ax.set_xticks([1, 5, 10, 20, 50, 104])
    ax.grid(alpha=.23)
    ax.legend(fontsize=7.3, ncol=2, loc="lower left")
    ax.set_title("Uniform weak scaling; supplemental comparison candidate", fontsize=10)
    fig.savefig(OUT / "wor223_weak_comparison_candidate.pdf")
    fig.savefig(OUT / "wor223_weak_comparison_candidate.png", dpi=210)
    plt.close(fig)


def main():
    rows = load_rows(sys.argv[1:])
    with (OUT / "all_validated_runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    allocations = allocation_summary(rows)
    with (OUT / "allocation_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allocations[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(allocations)
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        for s in summary:
            w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k,v in s.items()})
    (OUT / "summary.json").write_text(json.dumps(dict(
        protocol="Fixed source 54494e9e / src tree 62db17d4; 64^3 cells/rank; 112 ranks/active node; dt=1e-4; 1 warm-up + 90 timed steps",
        exclusion_rule="Before aggregation: include a run only when it completed all 90 timed steps, has all 112*nodes rank timing and RSS records, correct hashes/placement/dt/cell count, normal termination, and required solver convergence. Never exclude a valid slow run. A timed-out allocation may contribute individually completed, validated process runs.",
        inference="Nested bootstrap samples allocations then process runs. A cluster CI is omitted if either target or denominator has fewer than two allocations. With 2–4 allocations CIs remain unstable and do not account for calendar-time selection or hardware confounding. P-test-a cnb one-node controls are a separate sensitivity cohort, not pooled with M-node denominators.",
        bootstrap_draws=10000, bootstrap_seed=20261210,
        conditions=summary,
        invalid_runs=[r for r in rows if r["status"] != "valid"]), indent=2)+"\n")
    figure(summary, rows)
    print(json.dumps({"conditions": len(summary), "valid_runs": sum(r["status"] == "valid" for r in rows),
                      "invalid_runs": sum(r["status"] != "valid" for r in rows)}))


if __name__ == "__main__":
    main()
