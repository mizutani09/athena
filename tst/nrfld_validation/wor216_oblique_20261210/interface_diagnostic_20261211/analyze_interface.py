#!/usr/bin/env python3
"""Isolate the fixed-SMR interface error using archived Fourier runs.

The flux check inserts the analytic BE cell averages into the production
coarse/fine two-point face formula. It does not modify the solver.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import re

import h5py
import matplotlib.pyplot as plt
import numpy as np


D = 0.06245676208333333
K = np.array([2 * math.pi, 2 * math.pi / 1.75, 2 * math.pi / 1.75])
DT = 0.00025
AM = 0.05 / (1 + D * float(np.dot(K, K)) * DT) ** 12
PATTERN = re.compile(r"(\w+)=([\w.+-]+)")


def exact(edges: list[np.ndarray], amplitude: float) -> np.ndarray:
    centers = [0.5 * (e[1:] + e[:-1]) for e in edges]
    widths = [np.diff(e) for e in edges]
    phase = sum(k * c.reshape(s) for k, c, s in zip(K, centers,
                ((1, 1, -1), (1, -1, 1), (-1, 1, 1))))
    average = np.prod(np.array([1.0]))
    for k, width, shape in zip(K, widths,
                               ((1, 1, -1), (1, -1, 1), (-1, 1, 1))):
        average = average * np.sinc(k * width / (2 * math.pi)).reshape(shape)
    return 1 + amplitude * average * np.cos(phase)


def profile(run: Path) -> tuple[np.ndarray, np.ndarray, float]:
    hdf = sorted(run.glob("*.fields.*.athdf"))[-1]
    accum: dict[float, list[float]] = {}
    total_error = total_volume = 0.0
    with h5py.File(hdf) as f:
        names = [v.decode() if isinstance(v, bytes) else v
                 for v in f.attrs["VariableNames"]]
        index = names.index("Er")
        for b in range(len(f["Levels"])):
            edges = [np.asarray(f[f"x{axis}f"][b], dtype=float)
                     for axis in (1, 2, 3)]
            value = np.asarray(f["user_out_var"][index, b], dtype=float)
            error = np.abs(value - exact(edges, AM))
            widths = [np.diff(e) for e in edges]
            x = 0.5 * (edges[0][:-1] + edges[0][1:])
            area = widths[2][:, None] * widths[1][None, :]
            for i, center in enumerate(x):
                key = round(float(center), 13)
                entry = accum.setdefault(key, [0.0, 0.0])
                entry[0] += float(np.sum(error[:, :, i] * area) * widths[0][i])
                entry[1] += float(np.sum(area) * widths[0][i])
                total_error += float(np.sum(error[:, :, i] * area) * widths[0][i])
                total_volume += float(np.sum(area) * widths[0][i])
    xs = np.array(sorted(accum))
    vals = np.array([accum[x][0] / accum[x][1] for x in xs])
    return xs, vals, total_error / total_volume


def flux_check(log: Path, root_n: int) -> np.ndarray:
    h = 1.0 / root_n
    hf = h / 2
    sinc_f = float(np.prod(np.sinc(K * hf / (2 * math.pi))))
    sinc_c = float(np.prod(np.sinc(K * h / (2 * math.pi))))
    result = []
    for line in log.read_text().splitlines():
        if not line.startswith("[NR_SUBFACE_FLUX]"):
            continue
        values = dict(PATTERN.findall(line))
        x, y, z = [float(values[q]) for q in ("x", "y", "z")]
        direction = 1 if abs(x - .25) < 1e-12 else -1
        xf, xc = x + direction * hf / 2, x - direction * h / 2
        yc = (math.floor((y + 1e-12) / h) + .5) * h
        zc = (math.floor((z + 1e-12) / h) + .5) * h

        def cell(xx: float, yy: float, zz: float, sinc: float) -> float:
            return 1 + AM * sinc * math.cos(K[0]*xx + K[1]*yy + K[2]*zz)

        fine = cell(xf, y, z, sinc_f)
        coarse = cell(xc, yc, zc, sinc_c)
        offset = .5*(fine-cell(xf, 2*yc-y, z, sinc_f)) + \
                 .5*(fine-cell(xf, y, 2*zc-z, sinc_f))
        discrete = -D * (fine - coarse - offset) / (.75*h)
        face_sinc = np.sinc(K[1]*hf/(2*math.pi)) * \
                    np.sinc(K[2]*hf/(2*math.pi))
        reference = direction * D * AM * K[0] * \
                    math.sin(K[0]*x + K[1]*y + K[2]*z) * face_sinc
        result.append((x, y, z, float(values["inward_flux"]), discrete, reference))
    return np.array(result)


def analytic_stencil_error(n: int, mode: str, method: str) -> float:
    """Mean |face-flux error| for exact cell averages at an x=.25 interface."""
    h, hf = 1/n, 1/(2*n)
    k = np.array([2*math.pi, 2*math.pi/1.75 if mode != "normal" else 0.,
                  2*math.pi/1.75 if mode == "volume" else 0.])
    amplitude = .05 / (1+D*float(np.dot(k,k))*DT)**12
    y = (np.arange(round(1.75/hf))+.5)*hf
    z = (np.arange(round(1.75/hf))+.5)*hf
    yy, zz = np.meshgrid(y,z)
    yc = (np.floor(yy/h)+.5)*h
    zc = (np.floor(zz/h)+.5)*h
    sf = np.prod(np.sinc(k*hf/(2*math.pi)))
    sc = np.prod(np.sinc(k*h/(2*math.pi)))
    xf, xc = .25+hf/2, .25-h/2

    def cell(x, y, z, sinc):
        return 1+amplitude*sinc*np.cos(k[0]*x+k[1]*y+k[2]*z)

    fine = cell(xf, yy, zz, sf)
    fine_next = cell(xf+hf, yy, zz, sf)
    coarse = cell(xc, yc, zc, sc)
    offset = 0.
    tangent = method.removeprefix("quadratic_")
    if tangent == "current":
        offset = .5*(fine-cell(xf,2*yc-yy,zz,sf)) + \
                 .5*(fine-cell(xf,yy,2*zc-zz,sf))
    elif tangent == "bilinear":
        offset = fine-.25*(fine+cell(xf,2*yc-yy,zz,sf)
                            +cell(xf,yy,2*zc-zz,sf)
                            +cell(xf,2*yc-yy,2*zc-zz,sf))
    elif tangent == "exact_tangential":
        subface_sinc = np.sinc(k[0]*h/(2*math.pi))*np.prod(
            np.sinc(k[1:]*hf/(2*math.pi)))
        offset = cell(xc,yy,zz,subface_sinc)-coarse
    elif tangent != "none":
        raise ValueError(method)
    if method.startswith("quadratic_"):
        # Three cell averages give a quadratic-consistent normal gradient.
        # This is an offline truncation test, not a production solver flux.
        stencil = -D*((fine-coarse-offset)/h + .5*(fine_next-fine)/h)
    else:
        stencil = -D*(fine-coarse-offset)/(.75*h)
    face_sinc = np.prod(np.sinc(k[1:]*hf/(2*math.pi)))
    physical = D*amplitude*k[0]*np.sin(k[0]*.25+k[1]*yy+k[2]*zz)*face_sinc
    return float(np.mean(np.abs(stencil-physical)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n32", type=Path, required=True)
    p.add_argument("--n64", type=Path, required=True)
    p.add_argument("--diagnostic", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    profile_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    cases = [(args.n32, "uniform", "Uniform $h=1/64$", "#333333", "--"),
             (args.n64, "uniform", "Uniform $h=1/128$", "#777777", ":"),
             (args.n64, "smr_on", "SMR, reconstruction on", "#0072B2", "-"),
             (args.n64, "smr_off", "SMR, reconstruction off", "#D55E00", "-")]
    metrics = {}
    for base, kind, label, color, linestyle in cases:
        matches = sorted(base.glob(
            f"m1_1_1_l1_1p75_1p75_s1_n{32 if base==args.n32 else 64}_{kind}*"))
        if len(matches) != 1:
            raise ValueError(f"expected one archived run for {label}: {matches}")
        run = matches[0]
        x, e, l1 = profile(run)
        metrics[label] = l1
        axes[0].semilogy(x, e, label=label, color=color, ls=linestyle, lw=1.35)
        profile_rows.extend(dict(case=label, x=f"{xi:.13g}", mean_absolute_error=f"{ei:.16e}")
                            for xi, ei in zip(x, e))
    for face in (.25, .75):
        axes[0].axvline(face, color="0.65", lw=.8)
    axes[0].set(xlabel="$x$", ylabel=r"Mean absolute $E_\mathrm{r}$ error over $y,z$",
                xlim=(0, 1), ylim=(1e-9, 1e-4))
    axes[0].legend(fontsize=8, loc="upper center")
    with (args.out / "x_error_profile.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("case", "x", "mean_absolute_error"))
        writer.writeheader(); writer.writerows(profile_rows)
    sample = flux_check(args.diagnostic / "face_rank_0.log", 32)
    actual = sample[:, 3] - sample[:, 5]
    predicted = sample[:, 4] - sample[:, 5]
    axes[1].scatter(predicted[::12], actual[::12], s=2, alpha=.22,
                    color="#0072B2", rasterized=True)
    limit = max(np.max(abs(actual)), np.max(abs(predicted))) * 1.05
    axes[1].plot([-limit, limit], [-limit, limit], color="0.25", lw=1)
    axes[1].set(xlabel="Analytic cell averages in interface stencil:\nflux error",
                ylabel="Measured solver flux error", xlim=(-limit, limit),
                ylim=(-limit, limit))
    corr = float(np.corrcoef(actual, predicted)[0, 1])
    axes[1].text(.04, .96, f"$r={corr:.3f}$; {len(sample):,} subfaces",
                 transform=axes[1].transAxes, va="top", fontsize=9)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(args.out / f"interface_error_diagnosis.{suffix}", dpi=200)
    with (args.out / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("metric", "value"))
        for label, value in metrics.items(): writer.writerow((f"L1 {label}", f"{value:.16e}"))
        writer.writerow(("flux_subface_count", len(sample)))
        writer.writerow(("flux_error_correlation", f"{corr:.16e}"))
        writer.writerow(("actual_flux_error_mean_absolute", f"{np.mean(abs(actual)):.16e}"))
        writer.writerow(("analytic_stencil_flux_error_mean_absolute", f"{np.mean(abs(predicted)):.16e}"))
    with (args.out / "analytic_stencil_scaling.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("mode", "root_n", "method", "mean_absolute_flux_error"))
        for mode in ("normal", "planar", "volume"):
            for n in (32,64,128):
                for method in ("none","current","bilinear","exact_tangential",
                               "quadratic_current","quadratic_bilinear",
                               "quadratic_exact_tangential"):
                    writer.writerow((mode,n,method,
                                     f"{analytic_stencil_error(n,mode,method):.16e}"))
    print(metrics, "flux correlation", corr)


if __name__ == "__main__": main()
