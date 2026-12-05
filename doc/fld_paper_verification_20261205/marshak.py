#!/usr/bin/env python3
"""Overlay the archived finite and extended Marshak domains."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = Path("/mnt/d/output/rad")
CASES = {
    "z5_n256": ROOT / "validation_marshak_20261102_202510_JST/cases/n256",
    "z7p5_n384": ROOT / "marshak_followups_20261125_JST/extended_z7p5_n384/cases/n384",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = {key: np.genfromtxt(value / "profile_final.csv", delimiter=",", names=True)
         for key, value in CASES.items()}
    a, b = p.values()
    assert len(a) == 256 and len(b) == 384
    assert np.max(np.abs(a["x_dimless"] - b["x_dimless"][:256])) < 1e-5
    assert np.max(np.abs(a["u_analytic"] - b["u_analytic"][:256])) < 1e-10
    assert np.max(np.abs(a["v_analytic"] - b["v_analytic"][:256])) < 1e-10
    out = {"dx_cm": 5/256, "dimensionless_time": 0.3, "cases": {}}
    for key, path in CASES.items():
        out["cases"][key] = {name: sha(path / name) for name in ("profile_final.csv", "input.used", "run.log")}
    out["at_original_last_cell"] = {
        field: {key: float(p[key][field][255] / p[key][field+"_analytic"][255])
                for key in p}
        for field in ("u", "v")}
    with (OUT / "marshak_overlay.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("domain", "chi", "u", "u_analytic", "v", "v_analytic"))
        for key, arr in p.items():
            w.writerows((key, *row) for row in zip(*(arr[name] for name in
                ("x_dimless", "u", "u_analytic", "v", "v_analytic"))))
    fig, ax = plt.subplots(figsize=(7, 5))
    for field, color, marker, style in (("u", "tab:blue", "o", "--"),
                                        ("v", "tab:orange", "s", "-.")):
        ax.loglog(a["x_dimless"], a[field+"_analytic"], color="0.25", ls=style,
                  label=f"analytic {field}")
        ax.loglog(a["x_dimless"][::4], a[field][::4], ls="none", marker=marker,
                  color=color, ms=4, label=f"{field}: 5 cm")
        ax.loglog(b["x_dimless"][::4], b[field][::4], ls="none", marker=marker,
                  mfc="none", mec=color, ms=4, label=f"{field}: 7.5 cm")
    ax.set(xlabel=r"Dimensionless position $\chi$", ylabel="$u, v$",
           xlim=(a["x_dimless"][0]/1.05, a["x_dimless"][-1]*1.05))
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "marshak_overlay.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    (OUT / "marshak_metrics.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(out["at_original_last_cell"], indent=2))


if __name__ == "__main__":
    main()
