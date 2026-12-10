# WOR-224 Mach 2 shock: PPM (`xorder=3`) versus PPM-fast (`xorder=3f`)

## Question and scope

The completed WOR-224 Mach 2 PPM runs used `time/xorder=3`, not `3f`.
This isolated comparison tests whether `3f` changes the one-cell gas-temperature
spike or the error against the independent semianalytic BVP. It does not change
the publication solver or the adopted Mach 2 result.

## Source and method

- Fixed publication source: commit
  `54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree
  `62db17d416cd7f2e733b134d95f939a7c33746cf`.
- Isolated reconstruction overlay: build commit
  `afe653f3c7a3fed34e61d21d9f593b53d7110cc8`, `src` tree
  `e422a2b834c3f7b4c62900a2f9540a0d41bf6350`. The overlay adds
  `3f`/`wenoz` reconstruction choices from Athena++ `origin/master`
  commit `053bc738d5c85dac717326b4338b34c7db4e715d`.
  The publication `xorder=3` code path and the FLD implicit solver are
  unchanged. `3f` selects the PPM-fast implementation for hydro primitive
  variables and the explicit FLD closure scalar. See
  `src/reconstruct/reconstruction.cpp` and `src/reconstruct/ppm.cpp`.
- The radiative-shock pgen is byte-identical to the fixed publication source
  (SHA-256 `cd2d9fd0c110b6264a17e5785d9b832a04602de27819aebaebabec7e80b90f9c`).
- Same optimized binary for all four comparisons: SHA-256
  `938c094c41b3de07216aace0a6a285b6f6e7d4a52170775b242ff5e9ad2c90c2`.
  It uses `-O3`, double precision, native Newton-FGMRES+MG and HDF5 double
  output. The configuration and compiler details are in `build_config.txt`.
- Local WSL Intel i7-14700 machine, Open MPI v5.0.10, eight MPI ranks per run, no simultaneous
  benchmark jobs. These are numerical comparisons, not performance timings.
- Matched N256 and N512 pairs keep the input identical except for `xorder`
  and output `problem_id`. They use RK2, the same solver thresholds, cubic
  cells, face-aligned initial shock, and physical endpoint `t=0.05 s`.
  The exact inputs are under `inputs/` and in each local run's `input.used`.
- Independent semianalytic BVP:
  `../reference/radiative_shock/mach2_semianalytic_bvp.csv`, SHA-256
  `ae0b0ae9aeb47beeb986739e00235e9a519c791be7c2678aeb5d49f0eaa2b835`.
  Numerical profiles are aligned by the strongest density jump. Error norms
  compare numerical cell values with conservative cell averages of BVP density,
  pressure, and radiation energy. The BVP gas temperature comparison uses
  averaged pressure divided by averaged density and the same gas constant.

## Reproduction

Use `prepare_inputs.py` to regenerate the `3f` input files from the archived
`3` inputs. Run `run_local_case.sh` in a new run directory for each case. It
checks the binary SHA, records source/input/binary hashes and resources,
and refuses to overwrite an existing run. Run `analyze.py` after all four
completed runs to regenerate the CSV and PDF/PNG figure in `results/`.
Raw input, HDF, history, stdout/stderr and resource logs are preserved under
`/home/kosuke/simulation/wor224_mach2_3f_runs_20261210/`.

One initial N256 `xorder=3` control was interrupted by SIGTERM at
`t=0.03657 s` despite normal solver diagnostics up to that point. It is kept
as `control_n256/` and excluded from the comparison. The fresh
`control_n256_retry1/` completed successfully.

The manuscript-style figure is generated separately from the audited profile
CSVs by `plot_mach2_paper_style.py`. It repeats the paper's Mach 2 density-over-
temperature layout in two columns (N256 and N512), full `x=-800..400 cm` range,
grey dashed semianalytic reference, 6-point numerical markers, DejaVu Sans,
20-point axes/ticks, 25-point x labels, 16-point density legend, 2-point
reference lines, and 1.2-point spines. It also writes a local gas-temperature
zoom for seeing the one-cell difference. Change the named `STYLE`, `X_BOUNDS`,
`LOCAL_BOUNDS`, `FIGSIZE`, and size constants near the top of that script for
editorial adjustments, then run:

```bash
python3 tst/nrfld_validation/wor221_226_20261209/wor224_mach2_3f/analyze.py
python3 tst/nrfld_validation/wor221_226_20261209/wor224_mach2_3f/plot_mach2_paper_style.py
```

The first command validates the logs and writes CSV; the second only replots
those CSV files and the archived BVP. It follows the paper's source
`fld-paper/figs/wor107/replot.py:radiative_shock_mach2` without editing the
paper repository. The bottom legend abbreviates gas and radiation
temperatures as `T_g` and `T_r`; the grey dashed and dotted curves are their
respective semianalytic reference profiles.

Primary outputs under `results/` are
`wor224_mach2_3_vs_3f_paper_style.pdf` (full manuscript-like layout),
`wor224_mach2_3_vs_3f_local_zoom.pdf` (shock-temperature detail),
`wor224_mach2_3_vs_3f_metrics.csv` and the four
`wor224_mach2_n*_profile.csv` files. PNG previews with the same stems are
also generated.

## Interpretation

The `3f` implementation uses a different reconstruction/limiting path than
the publication PPM. A difference in a narrow temperature spike is a
reconstruction sensitivity, not by itself a demonstration of higher accuracy.
The local cell-averaged BVP error, integrated positive temperature error,
shock alignment, late-time stationarity, and solver convergence must be read
together.

| $N_x$ | `xorder` | Peak $T_{\rm gas}$ [K] | Local $T_{\rm gas}$ relative $L_1$ | Wide $E_{\rm rad}$ relative $L_1$ | $T_{\max}$ change, 0.04–0.05 s |
|---:|:---:|---:|---:|---:|---:|
| 256 | `3`  | 227.294057 | 0.00781518 | 0.00351992 | −0.3813% |
| 256 | `3f` | 219.939529 | 0.00781955 | 0.00264052 | −0.00318% |
| 512 | `3`  | 220.086897 | 0.00414411 | 0.00553450 | −0.00318% |
| 512 | `3f` | 220.086910 | 0.00414476 | 0.00553496 | −0.00318% |

The BVP point peak is 220.415 K; its pressure/density cell-reference peaks
are 220.281 K at N256 and 220.356 K at N512. The N256 conventional PPM
one-cell peak falls by 7.35 K with `3f`, but the local relative $L_1$ error
changes by only +0.056%. At N512 the two peak temperatures differ by only
1.3e-5 K, and local $L_1$ differs by +0.016%. Thus the isolated coarse-grid
peak is sensitive to reconstruction, while the finer-grid solutions overlap.
`3f` offers no demonstrated improvement in the local profile norm and should
not replace the publication code or adopted shock result on this evidence.

All four runs reach 0.05 s with positive saved density, gas temperature and
radiation energy. N256 uses 10,153 cycles and N512 uses 20,304 cycles for
either order. Every logged Newton solve converged strictly (at most two
iterations), the maximum accepted Newton residual is below 3.6e-15, the
maximum true FGMRES residual is below 3.37e-9 against the logged 1e-8 target,
and no backup event is recorded. The strongest density jump has the same
alignment within each pair. The gas-temperature maximum changes little
between 0.04 and 0.05 s except for N256 `3`; this scalar check does not
establish full-profile stationarity. The steady BVP is an independent
comparison and may differ from the finite-time numerical state.

The figure overlays the BVP point curve and numerical cell values. The CSV
norms use cell-averaged BVP references; these are intentionally distinct.

Suggested supplementary caption: *Mach 2 subcritical radiative-shock profiles
at $t=0.05$ s, computed with conventional PPM (`xorder=3`) and fast PPM
(`xorder=3f`) using identical RK2 and FLD settings. The columns show N256 and
N512, with density above gas and radiation temperatures. Numerical cell
values are aligned by the strongest density jump; grey dashed gas/density and
dotted radiation-temperature curves are the steady semianalytic reference.
The coarse-grid gas-temperature peak depends on reconstruction, whereas the
N512 profiles nearly coincide.*

The author's 2026-12-10 manuscript decision includes no new Mach 2 figure;
these PDFs are supplementary analysis candidates for author review. No TeX or
production solver was changed.
