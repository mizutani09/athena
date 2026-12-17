# WOR-216 shifted Gaussian pulse: position and wall-time check

This is an isolated verification exercise. The production NR-FLD solver,
publication source, defaults, and paper TeX were not changed.

## Source and build

- Verification pgen commit: `a959caa90a320c1327eab779f3da63eb8127a54c`
- `src` tree: `83c3af602368e874e6797fcf3e30976648e8f817`
- Pgen SHA-256: `3a8da8483bca9afbab0cbabe6086b78adbf81dc85b2fd7c316b7cc8f6f803e83`
- XD binary SHA-256: `93424365c1e5df63ea2bfa68870041dfb163f6d7fd06c6c267faaad104be70a4`
- Build: `mpicxx -O3 -std=c++11`, double precision, 2 ghost cells,
  MPI, HDF5, NR-FLD, no OpenMP; configure and full Makefile in raw archive.
- The only source addition relative to the previous sinusoidal-Gaussian test is
  opt-in `gaussian_periodic_images=true` in the verification pgen. For each
  coordinate, it sums image shifts -1, 0, 1 in the exact cell average.
  Images beyond one box length are negligible at `sigma=0.06`.

## Problem and comparison

Periodic `[0,1]^3`; `D(x) = D0 [1+0.5 cos(2 pi x)]`,
`D0=0.06245676208333333`. Initial radiation field is a positive periodic
Gaussian with `E0=1`, `A=0.05`, `sigma=0.06`. Fixed `lambda=1/3`, constant
opacity, radiation-only diffusion, no gas motion/coupling/radiation force.
The static-refined cube is `[0.25,0.75]^3`. Uniform grids are 32, 40, 64,
80, and 128 per dimension. Static-refined grids have root/finest 32/64 and
64/128; all cells and MeshBlocks are cubic. All runs take 12 fixed steps of
`dt=0.00025` to `t=0.003`, using Newton and FGMRES tolerances `1e-10`.

Gaussian centers are `(0.5,0.5,0.5)` (center), `(0.25,0.5,0.5)` (one face),
`(0.125,0.5,0.5)` (coarse region), `(0.375,0.625,0.375)` (diagonal), and
`(0.25,0.25,0.25)` (three-face corner). The setup image shows their x-y
positions at a slice through each center's z coordinate.

The independent reference expands the periodic Gaussian in Fourier modes;
the center coordinates enter only as Fourier phases. The sinusoidal `D(x)`
gives a tridiagonal Fourier-Galerkin backward-Euler system for each transverse
mode. `analyze_shifted.py` solves it with cutoffs 32 and 40, verifies their
agreement, evaluates exact Fourier cell averages, and measures volume-weighted
L1/L2/Linf against the HDF cell averages. It also checks the exact initial
cell averages, final time, true linear residual, Newton status, positivity,
energy conservation, density field, and opacity consistency.

## Timing protocol

XD job IDs 366972–366976 correspond to center, face, coarse, diagonal, and
corner. Job 366968 was a separate pilot and is excluded from statistics.
Each job reserves all 224 logical CPUs of one P-debug node; the actual
Athena++ command starts 64 MPI ranks. XD ignores `--exclusive` for a
single-node request, so the full CPU allocation supplies node exclusivity.
Each position's seven grids are run three times in alternating order, with
21 separate MPI launches. `time.txt` records total wall time, including
initialization, launch, HDF output, and finalization. The plot uses the median
and observed min–max of all three valid runs, with no discretionary outlier
removal. These wall times cannot be interpreted as a pure solver-kernel speed.

The seven grid configurations for each position use one binary and the same
64-rank placement and physics. SMR 32/64 has 61,440 active cells versus
uniform 40^3 = 64,000; SMR 64/128 has 491,520 versus uniform 80^3 = 512,000.

## Regeneration

```bash
python3 prepare_inputs.py
python3 analyze_shifted.py /mnt/d/output/simulation/wor216_shifted_pulse_20261218 \
  --out /mnt/d/output/simulation/wor216_shifted_pulse_20261218/results/run_metrics.csv
python3 make_report.py \
  /mnt/d/output/simulation/wor216_shifted_pulse_20261218/results/run_metrics.csv \
  --out /mnt/d/output/simulation/wor216_shifted_pulse_20261218/report
```

The raw directory contains inputs, Slurm scripts/job logs, all MPI logs,
per-run `hashes.txt` and `time.txt`, status files, and initial/final HDF.
`run_metrics.csv` retains every valid launch; `summary.csv` contains medians,
ranges, solver iteration totals, and matched active-cell ratios.
