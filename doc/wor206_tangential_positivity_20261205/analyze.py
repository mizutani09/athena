#!/usr/bin/env python3
"""Compare bounded tangential AMR reconstruction with the stored controls."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "doc/wor206_amr_qualification_20261205"))
from analyze import compare, energy, load, measured_front, radial_profile, regrid_case  # noqa: E402


def state(directory):
    files = sorted(directory.glob("*.full3d.*.athdf"))
    if len(files) != 2:
        raise ValueError(f"expected initial and final HDF snapshots in {directory}")
    return load(files[-1])


def front(s):
    return float(measured_front(radial_profile(s, {})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-runs", type=Path, required=True)
    parser.add_argument("--previous-runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    c, p = args.candidate_runs, args.previous_runs
    def prior(packaged, original):
        path = p/packaged
        return path if path.exists() else p/original
    paths = {
        "uniform100": prior("uniform100", "uniform64"),
        "static50_off": prior("static50", "static50_default"),
        "static50_on_bounded": c / "static50_default_full",
        "static25_off": c / "static25_off_full",
        "static25_on_bounded": c / "static25_default_full",
        "static25_on_unbounded": prior("static25", "static25_full"),
        "paper_off": prior("paper_amr", "adaptive200_default"),
        "paper_on_bounded": c / "paper_amr_default_full",
    }
    states = {name: state(path) for name, path in paths.items()}
    result = {"cases": {name: {"path": str(paths[name]), "front_10K_cm": front(s),
                              **energy(paths[name])}
                        for name, s in states.items()}}
    for name in ("static50_off", "static50_on_bounded",
                 "static25_off", "static25_on_bounded",
                 "static25_on_unbounded"):
        result["cases"][name]["vs_uniform100"] = compare(
            states["uniform100"], states[name], -100., 3.125)
    result["paper_equal_fields"] = {
        key: bool(np.array_equal(states["paper_off"][key],
                                 states["paper_on_bounded"][key]))
        for key in ("x", "y", "z", "Tgas", "Erad")}
    result["static25_bounded_unbounded_equal_fields"] = {
        key: bool(np.array_equal(states["static25_on_bounded"][key],
                                 states["static25_on_unbounded"][key]))
        for key in ("x", "y", "z", "Tgas", "Erad")}
    result["regridding"] = regrid_case(c/"regrid_default/restart_seed",
                                      c/"regrid_default/restart_refine", args.out)
    topology_csv = args.out/"regrid_topology.csv"
    topology_csv.write_bytes(topology_csv.read_bytes().replace(b"\r\n", b"\n"))
    result["test_c"] = {}
    for limiter, candidate, baseline in (
            ("fixed", "testc_limited_default_n32", "testc_unlimited_n32"),
            ("variable", "testc_limited_variable_n32",
             "testc_unlimited_variable_n32")):
        tc_on = json.loads((c/candidate/"summary.json").read_text())
        tc_off = json.loads((c/baseline/"summary.json").read_text())
        for entries in (tc_on, tc_off):
            for entry in entries:
                entry.pop("wall_seconds", None)
        base = c / candidate / "n32_shared"
        control = c / baseline / "n32_shared"
        vtk = sorted(base.glob("*.vtk"))
        result["test_c"][limiter] = {
            "same_summary": tc_on == tc_off,
            "shared_vtk_files": len(vtk),
            "shared_vtk_all_identical": all(
                f.read_bytes() == (control/f.name).read_bytes() for f in vtk),
            "shared_result": tc_on[-1],
        }

    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    for name, style in (("uniform100", "k-"), ("static50_off", "C0--"),
                        ("static50_on_bounded", "C1-")):
        prof = radial_profile(states[name], {})
        ax.plot(prof["radius_cm"], prof["Tgas_K"], style, label=name)
    ax.set(xlim=(35, 75), ylim=(0, 50), xlabel="Radius (cm)",
           ylabel="Gas temperature (K)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(args.out/"static50_tangent_comparison.pdf",
                metadata={"CreationDate": None})
    plt.close(fig)
    (args.out/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"paper_equal_fields": result["paper_equal_fields"],
                      "static25_bounded_unbounded_equal_fields":
                          result["static25_bounded_unbounded_equal_fields"],
                      "test_c_checks": {name: {
                          "same_summary": value["same_summary"],
                          "shared_vtk_all_identical": value["shared_vtk_all_identical"]}
                          for name, value in result["test_c"].items()}}, indent=2))


if __name__ == "__main__":
    main()
