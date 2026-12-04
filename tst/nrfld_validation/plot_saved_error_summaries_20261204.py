#!/usr/bin/env python3
"""Plot archived WOR-59 and WOR-119 metrics without rerunning simulations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--streaming", type=Path, required=True)
    parser.add_argument("--shock", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    streaming = json.loads(args.streaming.read_text())["cases"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for key in ("n128_d2", "n128_d20", "n128_d100"):
        row = streaming[key]
        ax.scatter(row["dt_s"], -row["x50_error_cm"], s=55, label=key)
    ax.set_xscale("log")
    ax.set_xlabel("time step (s), N=128")
    ax.set_ylabel("50% front delay against $x_0+ct$ (cm)")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "streaming_timestep_delay.png", dpi=160)
    plt.close(fig)

    shock = json.loads(args.shock.read_text())["comparison"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name, label in (("rho", "density"), ("velocity", "$v_x$"),
                        ("total_pressure", "total pressure"),
                        ("radiation_energy", "$E_r$")):
        ns = (64, 128, 256, 512, 1024)
        values = [shock[f"n{n}"][name]["relative_l1"] for n in ns]
        ax.plot(ns, values, marker="o", label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([64, 128, 256, 512, 1024], ["64", "128", "256", "512", "1024"])
    ax.set_xlabel("FLD cells")
    ax.set_ylabel("relative $L_1$ against Rad EoS N=4096")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "shock_tube_saved_convergence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
