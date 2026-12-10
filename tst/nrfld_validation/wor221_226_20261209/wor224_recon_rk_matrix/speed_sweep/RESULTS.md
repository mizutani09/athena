# WOR-224: pulse travel-distance and RK sensitivity

**Status, 2026-12-10:** the 24 matched moving-frame cases have completed:
three imposed speeds × four reconstructions (`3`, `3f`, `3c`, `wenoz`) ×
RK2/RK3. Eight static controls from XD job 360355 are reused at each speed.
The baseline `v_adv=1e6 cm/s` results come from that job; the `4e6` cases
come from jobs 360743–360744; the `8e6` cases come from jobs 360822 and
360831–360837. All physical comparisons use the same end time,
`t=4.8005617271e-5 s`, and the same x grid (`128 × 8 × 8`, cubic cells).
The imposed travel is 6.001, 24.003, or 48.006 x cells. The periodic
alignment uses the actual unrounded displacement, not an integer cell shift.

The publication baseline is `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). This isolated
reconstruction experiment used overlay commit
`1f8c06bfaf1d5b025b789aa2b9e95c33bde2fac7` (`src` tree
`e422a2b834c3f7b4c62900a2f9540a0d41bf6350`) with `3f` and `wenoz`
ported from master `053bc738d5c85dac717326b4338b34c7db4e715d`.
The MPI, optimized, double-HDF binary SHA-256 is
`32df02c482babb21753062f249dfce465e933a119594f3fa10d8425291177949`.
The v8 jobs used eight allocated CPUs each on P-debug. The v4 jobs used
eight CPUs each on P-test-a. Input and Slurm receipts are in the raw archive.

## Measured result

The table shows RK2. `Tgas frame L1` is the static-versus-periodically
aligned moving difference divided by the static pulse contrast. `|Δv|/v_adv`
is the maximum static-versus-aligned-moving x velocity difference after
removing the imposed bulk velocity, divided by the imposed speed. `RK L1`
compares the RK2 and RK3 **moving** Tgas profiles at the same speed and
reconstruction, using the same pulse-contrast denominator.

| Travel (cells) | Reconstruction | Tgas frame L1 | Erad frame L1 | Max abs(Δv)/v_adv | Moving Tgas RK L1 |
|---:|:---|---:|---:|---:|---:|
| 6.001 | 3 | 5.47660e-4 | 4.59882e-4 | 7.91627e-3 | 2.05988e-5 |
| 6.001 | 3f | 2.50150e-4 | 1.97338e-4 | 4.85349e-3 | 1.03536e-5 |
| 6.001 | 3c | 7.58297e-4 | 8.04156e-4 | 1.30416e-2 | 2.00417e-5 |
| 6.001 | wenoz | 3.05389e-4 | 2.34051e-4 | 5.05362e-3 | 1.28186e-5 |
| 24.003 | 3 | 1.23521e-3 | 1.00177e-3 | 7.40629e-3 | 3.16508e-5 |
| 24.003 | 3f | 1.05530e-3 | 8.27671e-4 | 4.38079e-3 | 1.12552e-5 |
| 24.003 | 3c | 7.49929e-4 | 6.72035e-4 | 2.77431e-3 | 2.04669e-5 |
| 24.003 | wenoz | 1.25477e-3 | 9.17207e-4 | 7.15358e-3 | 1.14031e-5 |
| 48.006 | 3 | 1.36346e-3 | 1.11369e-3 | 3.84284e-3 | 4.47099e-5 |
| 48.006 | 3f | 1.62972e-3 | 1.36059e-3 | 3.54778e-3 | 1.04160e-5 |
| 48.006 | 3c | 1.15482e-3 | 9.67361e-4 | 2.53219e-3 | 2.30167e-5 |
| 48.006 | wenoz | 1.35185e-3 | 1.02796e-3 | 3.41012e-3 | 1.14312e-5 |

RK3 gives nearly identical trends; its exact values, rho comparisons, and
all solver diagnostics are in `results/wor224_speed_sweep_metrics.csv`.
Increasing travel makes the frame difference more visible, but RK2/RK3
differences remain about `1.0e-5–4.5e-5` in the Tgas pulse-contrast L1
measure, much smaller than the frame contrast. Reconstruction ranking is
**not monotonic** with speed: `3f` has the smallest Tgas frame discrepancy
at six cells, while `3c` is smallest at 24 and 48 cells. The experiment
therefore does not support claiming one reconstruction universally better.
The larger travel changes the advective Courant number and number of steps,
so the changes cannot be assigned solely to reconstruction error.

The original 2×2 plot was also regenerated with the manuscript's
DejaVu Sans typography and line/marker sizes, without changing any
plotted value: `paper_style/wor224_speed_sweep_paper_style.pdf`. Its
replot script, provenance and the RK2/RK3 interpretation are in
`paper_style/README.md` and `paper_style/manifest.json`.

## Numerical audit and limitations

`analyze_speeds.py` independently reads all final HDF output and logs. It
checks identical physical end time, identical initial radiation/gas states
after removal of the boost (maximum relative mismatch `1.88e-16`), input
equivalence except the imposed speed and problem ID, positivity, accepted
Newton and true FGMRES convergence, conservation, and transverse uniformity.
Across all 24 moving runs, the largest accepted Newton max residual is
`9.993e-9`, the largest true linear relative residual is `9.997e-9`, both
below their logged `1e-8` targets. No backward retry or primary stagnation
occurred. The maximum absolute relative mass and total-energy drifts are
`4.85e-13` and `5.17e-13`; saved rho and Tgas transverse spreads are zero.

These are **frame-consistency** comparisons, not an error against an
independent exact solution. The accepted WOR-211 512³ Figure 10 is
unchanged. The result is suitable as a supplementary reconstruction/RK
sensitivity check, subject to paper-team judgment.

## Files and reproduction

- Figure: `results/wor224_speed_sweep_metrics.pdf` and `.png`.
- Full 24-row metrics: `results/wor224_speed_sweep_metrics.csv`.
- Analysis manifest and input hashes: `results/manifest.json`.
- Raw v8 archive: local
  `/home/kosuke/simulation/wor224_speed_sweep_runs_20261209/v8_completed_jobs.tar.gz`;
  Dropbox `dropbox:raw_packages/wor224_speed_sweep_20261209/v8_completed_jobs.tar.gz`;
  SHA-256 `dee50ee0ba1049aa7782bf37d589051cc3f2e3fee2ea16ad4f482217e3c7cbe9`.
- Raw v4 archive: local
  `/home/kosuke/simulation/wor224_speed_sweep_runs_20261209/v4_completed_jobs.tar.gz`;
  Dropbox `dropbox:raw_packages/wor224_speed_sweep_20261209/v4_completed_jobs.tar.gz`;
  SHA-256 `5407c72f166a38995fc8d68c567f8360a575948b2701547617527b880ab08316`.
- Original baseline raw: XD job 360355, locally at
  `/home/kosuke/simulation/wor224_recon_rk_matrix_runs_20261209/full_overlay_job360355`.
- Script: `analyze_speeds.py`; job map: `v8_debug_jobs.csv`; local Slurm
  summary: `/home/kosuke/simulation/wor224_speed_sweep_runs_20261209/v8_sacct_final.txt`.

The first v8 P-test submissions 360745–360746 received only one CPU and
timed out. Their partial output is retained as a failure record in
`dropbox:raw_packages/wor224_speed_sweep_20261209/failed_one_cpu_jobs.tar.gz`
and was excluded from the comparisons above.
