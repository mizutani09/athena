# WOR-216: selective positivity guard and three-dimensional Gaussian locations

## Scope and provenance

- Fixed publication source: `54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`. It is unchanged.
- Experimental branch: `codex/wor216-gaussian-guard-20261213`, based on central-cube experiment `3698762bf81a0fe8722c5ae0aed4b45bc2be219f`.
- The work is inspired by multiple Gaussian placements in Feng et al. (2018); it does **not** reproduce their Helmholtz exact-solution problem.
- Main periodic-scan XD jobs: 363821 (width 0.02), 363822 (width 0.04), both `COMPLETED`. Ledger jobs: 363831, 363832. 1 shared P-debug node, 32 MPI ranks, OMP 1, oneAPI compiler and parallel HDF5. Build and binary checksums are in the raw root's `source_hashes.txt`; the main binary SHA-256 is `4b967195cfcec4928011924862847ecb352e51e72def832e59089bc250028a83`.
- Raw periodic results: XD `/work/mizutaniks/wor216_guard_periodic_20261213`; local `/home/kosuke/simulation/wor216_guard_periodic_20261213`. Each run retains `input.used`, checksums, environment, all rank logs, HDF, history and return code.
- Earlier nonperiodic scan job 363814 is exploratory only. Job 363815 was canceled after discovering that the old Gaussian tails were not exactly periodic. Its results were **not** combined with the final scan. The first unfrozen-branch pilot 363810 stagnated; the frozen-mask pilot 363813 converged.

## Numerical setup

Periodic `[0,1]^3`, central fixed cube `[0.25,0.75]^3` refined once, root `32^3`, finest `64^3`, `8^3` cells per MeshBlock. Matched uniform `64^3` numerical reference. Positive Gaussian `Er=10^-8 + Σ_images exp(-|r-r0-image|^2/(2w^2))` with cell averages from separable error functions and periodic images. Sixteen positions include center, each side of a face, face itself, edge/corner inside/on/outside, reflections, and rotated x/y/z face controls. Widths `w=0.02,0.04`; 32 distinct setups. Smooth cuboidal material coefficient contrast 10; variable flux limiter, radiation-only diffusion, no gas motion, thermal exchange or radiation force. Fixed `dt=2.5e-8`, 12 steps to `t=3e-7`; Newton and FGMRES thresholds `1e-10`; MG pre/post 2/2. Build used `mpicxx` with `-O3 -std=c++11`. All other input settings are in the committed `.in` files.

`current` uses the established positive low-order normal ghost. `high` uses coarse tangential reconstruction plus normal quadratic interpolation everywhere. `guard` uses the high stencil unless `G_H=0.75F0+0.5Ct-0.25F1` is nonfinite, `F0` or `Ct` is nonpositive, or `G_H < 0.1 min(F0,Ct)`. It then uses the current normal/tangential stencil at that face. The face choice is frozen for the entire timestep so Newton/FGMRES sees one linearized branch. The shared face moments and correction moments select the same branch. The 10% margin is exploratory, not optimized.

## Results

| Width | Current success | Unguarded high success | Guard success | Guard/current L1 median* | Guard/current L1 range* |
|---|---:|---:|---:|---:|---:|
| 0.02 | 16/16 | 1/16 | 16/16 | 1.000 | 0.998–1.044 |
| 0.04 | 16/16 | 0/16 | 16/16 | 0.665 | 0.578–0.999 |

\*Center cases with current L1 below `1e-12` are omitted from the ratio, because the pulse barely reaches the interface. All 32 raw cases remain in the CSV. The high-stencil failures are negative reconstructed radiation energies, not slow convergence. No failed run is used in error statistics.

At width 0.04 and a Gaussian just inside an x, y or z face, the guard/current L1 ratio is `0.5776`; for an edge-inside center `0.5825` and corner-inside `0.5873`. At width 0.02 the main gain is avoiding the negative ghost: the solution error remains approximately the current method's value.

All 32 guard runs finished 12/12 converged steps, with no retry, minimum active Er `7.584e-9`, maximum true relative FGMRES residual `9.994e-11`, and maximum total Er drift `3.51e-14`. The current runs also finished 32/32, with maximum drift `1.31e-13`.

The direct integrated-flux ledger on the face-inside width-0.02 pilot paired 24 coarse/fine block faces. Both current and guard have maximum cancellation error `5.17e-26`, or `2.46e-16` relative to the largest integrated face flux. A global Jv check gives coarse/fine L2 relative discrepancy `5.339295687e-7` for current and `5.339295689e-7` for guard: no guard-specific increase, but a pre-existing discrepancy remains. Further coupled-FLD and mesh-variation checks are needed before production use.

Three short shared-node smooth runs produced rank-0 CPU-time medians `1.132 s` (current), `1.217 s` (high), `1.189 s` (guard), with FGMRES totals 60, 48 and 49. These are not dedicated-node benchmark values. The map-based face mask can add overhead; larger runs must measure it separately.

## Files

- Self-contained Japanese report: `results/guard_gaussian_report_ja_20261213.html`.
- Figures: `results/guard_gaussian_setup_20261213.pdf`, `results/guard_gaussian_scan_20261213.pdf`, `results/guard_gaussian_absolute_errors_20261213.pdf` (PNGs alongside).
- Case-level data: `results/guard_gaussian_periodic_scan_20261213.csv`; ledger and short timing CSVs beside it.
- Rebuild: `make_guard_gaussian_inputs_20261213.py`, `analyze_guard_gaussian_scan_20261213.py`, `analyze_guard_ledger_20261213.py`, `analyze_guard_timing_20261213.py`, `plot_guard_gaussian_scan_20261213.py`, `make_guard_report_20261213.py`; batch scripts `xd_guard_*.sbatch`.

**Decision:** The selective guard is feasible and prevented the tested positivity failures without a large observed short-run time cost. Its precision gain depends on Gaussian width and interface position. It remains an experimental candidate. Do not change the production default or the adopted paper figure yet.
