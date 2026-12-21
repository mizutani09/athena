# WOR-224/218: WENO-MZ in a Mach 2 radiative shock

2026-12-21. The completed N256 pilot does **not** show a consistent scientific advantage for WENO-MZ over PPM-fast (`xorder=3f`) or WENO-Z. We therefore did not extend this reconstruction comparison to Mach 5. This decision follows the author's conditional request; it does not change the existing Mach 5 verification or imply that WENO-MZ fails generally.

## Scope and provenance

All five full runs use the same source commit `6f77460754c5fc642af61a4bfd87415340de71c3`, unchanged `src/` tree `496ec9e92483946e26b319bac72d81449b4a1792`, and one optimized MPI/HDF5-double binary SHA-256 `df354061ee4c7b8d786cde08cfe1e2d9829572043fcce5ba333fa5f96cadacb9`. This is the audited WENO-MZ candidate, not the older frozen publication binary. The build configuration is in `BUILD.txt`. The five 100-cycle health runs and five full runs were sequential on one local machine using eight MPI ranks per run; exact inputs and per-run manifests are saved. Four requested methods are PLM (`xorder=2`), PPM-fast (`3f`), WENO-Z (`wenoz`), and WENO-MZ (`wenomz`). Classical PPM in Athena++ is `xorder=3`, so we also ran that as a fifth source-matched control for the paper's current Mach 2 figure. `3` and `3f` must not be labeled as the same method.

N256 Mach 2 physics follows the existing WOR-224 inputs: x∈[-1000,500] cm, 8×8 transverse cells with cubic 5.859375 cm spacing, 8³ MeshBlocks, face-aligned initial discontinuity at x=1.953125 cm, user-fixed x boundaries and periodic transverse boundaries, RK2, CFL 0.3, fixed limiter λ=1/3, Planck inverse-length coefficient 3.92664e-5 cm^-1, Rosseland coefficient 0.848902 cm^-1, and final time 0.05 s. Only `problem_id` and `time/xorder` vary among the full inputs. HDF profiles were saved at roughly 0.005 s intervals and HST every cycle. The source-tree PGen and FLD implicit operator were not modified. FGMRES uses its logged true relative target 1e-8; `nrfld/threshold=1e-12` is the MG setting, while the Newton max-norm target is 1e-12.

The independent steady two-branch BVP reference is `../reference/radiative_shock/mach2_semianalytic_bvp.csv`, SHA-256 `ae0b0ae9aeb47beeb986739e00235e9a519c791be7c2678aeb5d49f0eaa2b835`. Each profile is registered by the strongest adjacent density jump; every full run uses a +9.765625 cm shift. Reference density, pressure, and radiation energy are integrated over each numerical cell, including the jump cell. Cell-reference gas temperature is computed from averaged pressure/averaged density; radiation temperature is computed from averaged radiation energy. The grey figure curve is the point BVP solution. The BVP is steady and the numerical state is at finite time, so their difference is not purely a spatial-discretization error.

## Numerical comparison at t=0.05 s

The local temperature L1 covers cells wholly inside aligned x∈[-30,80] cm. The precursor errors cover [-300,-30] cm. All L1 values below are relative fractions, not percent. The width is the region around the maximum of `Tgas−Trad` above half that maximum, with straight interpolation between cell centers. The N256 cell-averaged BVP has gas peak 220.2812 K and width 55.1779 cm; its point peak is 220.4153 K.

| Method | Gas peak [K] | Peak minus BVP cell peak [K] | Local gas T L1 | Precursor gas T L1 | Precursor Trad L1 | Non-equilibrium half-max width [cm] | Local profile change, 0.045→0.05 s | Cycles | FGMRES iterations | Single-launch wall [s] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PLM | 222.9785 | +2.6972 | 0.0081546 | 0.0012815 | 0.0017645 | 48.7975 | 0.0002281 | 10153 | 142142 | 213.48 |
| PPM-fast (`3f`) | 219.9395 | −0.3417 | 0.0078196 | 0.0013672 | 0.0011137 | 55.8736 | 0.0002384 | 10153 | 142142 | 241.97 |
| WENO-Z | 219.8700 | −0.4112 | 0.0082199 | 0.0009738 | 0.0012717 | 56.0502 | 0.0001912 | 10153 | 142142 | 210.70 |
| WENO-MZ | 225.4930 | +5.2118 | 0.0076578 | 0.0010547 | 0.0013997 | 43.3821 | 0.0012397 | 10275 | 161887 | 216.18 |
| Classical PPM (`3`), auxiliary | 227.2941 | +7.0128 | 0.0078152 | 0.0018153 | 0.0022896 | 39.8947 | 0.0008341 | 10153 | 142142 | 241.92 |

WENO-MZ reduces the final local gas-temperature L1 by **2.1% relative to PPM-fast** (0.0078196→0.0076578). This small scalar gain comes with a much larger peak excess (+5.21 K versus −0.34 K for PPM-fast), a 21% narrower non-equilibrium width than the cell-averaged BVP, and visible alternating cell-to-cell temperature and density deviations near the shock. Its precursor gas-temperature error is below PPM-fast's but above WENO-Z's; its precursor radiation-temperature error is above both. Thus neither the precursor nor the spike has a consistent WENO-MZ advantage.

The late local gas-temperature profile change from approximately 0.045 to 0.05 s is **0.001240** for WENO-MZ, versus 0.000238 for PPM-fast. That change is about 7.7 times the 0.000162 difference between their final BVP local L1 values. The WENO-MZ maximum gas temperature varies by 0.121 K over 0.04–0.05 s (PPM-fast 0.009 K, WENO-Z 0.009 K). These data do not establish that WENO-MZ's small final-time L1 improvement persists at a stationary state. Classical PPM's 227.294 K peak reproduces the earlier same-condition result and confirms the `3`/`3f` distinction. PPM-fast gives a much closer peak and width than either classical PPM or WENO-MZ at N256.

The HST peak-temperature values are printed to 0.001 K, so their small ranges have that output-precision limit. The late local profile L1 uses double-precision HDF snapshots and does not share this limit.

## Numerical health and cost

All five 100-cycle checks completed. All five full runs reached exactly 0.05 s, retained positive density, gas pressure, gas/radiation temperature, and radiation energy, and had no logged fatal event, exceptional acceptance, or backup. Every accepted Newton solve converged below the configured 1e-12 max-norm target (worst WENO-MZ 5.98e-13). Every FGMRES solve met its logged true-relative target 1e-8 (worst WENO-MZ 9.997e-9). Maximum Newton iterations per accepted step was two. WENO-MZ used 10275 steps versus 10153 for the other methods and 161887 total FGMRES iterations versus 142142, about 14% more. The reported wall times are one launch per method on a shared local host and do not establish a stable speed ranking. The iteration count and positive fields do establish that this specific WENO-MZ case is solvable with the same solver settings.

The first multi-case launcher received an external SIGTERM while the initial WENO-Z case was at t≈0.01885 s. Its partial output was retained as `n256_wenoz_full_interrupted_session` and excluded. A fresh, single-case WENO-Z run completed at 0.05 s and is the only WENO-Z record in the table. The launcher termination was not a numerical solver failure.

## Figures, data, and decision

- `results/mach2_n256_four_methods.pdf` and `.png`: full gas/radiation temperature and shock zoom/density comparison against BVP point curves.
- `results/mach2_n256_shock_zoom_five_methods.pdf` and `.png`: author-review zoom of the shock region for PLM, classical PPM (`3`), PPM-fast (`3f`), WENO-Z, and WENO-MZ. The gas-temperature peak panel also marks cell-averaged BVP values. Regenerate from saved profile CSVs with `plot_mach2_shock_zoom.py`; no simulation is rerun.
- `results/mach2_n256_errors_and_time.pdf` and `.png`: cell-average BVP error near the shock, radiation precursor error, and the late maximum-temperature change. Lines connect saved cell centers or HST samples directly; no spline is applied to numerical results.
- `results/mach2_n256_metrics.csv`, `mach2_n256_profiles.csv`, and `mach2_n256_cell_average_error.csv`: exact numeric data for the four requested methods. `mach2_n256_classical_ppm_control.csv` and `_profile.csv` contain the auxiliary paper-method control. `run_manifest.json` identifies raw runs, source/binary/input hashes, and pilot completion.
- `inputs/`, `run_matrix.py`, and `analyze_mach2.py`: exact inputs and regeneration scripts. Raw run directory: `/home/kosuke/simulation/wor224_shock_wenomz_runs_20261221/`.

**Decision:** no Mach 5 WENO-MZ extension on this evidence. The Mach 2 result shows some reduction in one final-time local norm, but worse peak/width agreement, a weaker radiation-precursor result, pronounced near-shock oscillations, and larger late-time variation. The existing WOR-218 Mach 5 N4096/N8192 analysis already found important phase and time sensitivity; a high-cost WENO-MZ run is not justified by this Mach 2 pilot. WENO-MZ should not replace the adopted radiative-shock reconstruction or be added as a paper shock result on these data. No paper figure, text, solver default, or production source was changed.
