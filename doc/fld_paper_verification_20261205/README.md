# Paper Verification data, 2026-12-05

This package responds to [fld-paper draft PR 15](https://github.com/mizutani09/fld-paper/pull/15), Section 17 of `review/AUTHOR_WRITING_HANDOFF_20261204.md`. It contains simulation results and plot data only. The paper TeX and figures were not edited. Large HDF files remain in the raw paths named in the JSON metric files. Analysis scripts here regenerate the CSV, PDF, and metrics from those files. `manifest.json` records hashes of the portable package.

## Adoption table

| Test | Status | Paper data |
| --- | --- | --- |
| Coupling, WOR-210 | Ready | [low CSV](coupling_low.csv), [high CSV](coupling_high.csv), [preview PDF](coupling_figure_data.pdf), [metrics](coupling_metrics.json) |
| Marshak wave | Ready | [combined CSV](marshak_overlay.csv), [preview PDF](marshak_overlay.pdf), [metrics](marshak_metrics.json) |
| Thermal wave, WOR-206 | Uniform ready; AMR diagnostic pending source qualification | [uniform radial CSV](thermal_uniform64_radial.csv), [AMR radial CSV](thermal_amr32_radial.csv), [preview PDF](thermal_matched_diagnostic.pdf), [metrics](thermal_metrics.json) |
| Shock tube, WOR-119 | Corrected-source candidate | [N64 CSV](shock_n64.csv), [N128 CSV](shock_n128.csv), [N1024 CSV](shock_n1024.csv), [preview PDF](shock_figure_data.pdf), [metrics](shock_metrics.json) |
| Closed box, WOR-205 | Ready | [trajectory CSV](closed_box_conservation.csv), [preview PDF](closed_box_conservation.pdf), [metrics](closed_box_metrics.json) |

## Coupling

The new runs start from the original physical initial conditions, `dt0=1e-11 s`, growth factor 1.05, and the original CFL values 0.003 (cold) and 0.3 (hot). They use the frozen publication source `07a56f059cef8e60bbd9589ed574e3636e6fc353`, `src/` tree `746a47b858197419a21ad9662da3c6f3a92b5487`, local binary SHA-256 `0341a06f40361cb032fea3d50721c29514f6eae6362cc3b698125e8b882c4a25`. Only `time/nlim`, `time/tlim`, `job/problem_id`, and history output precision changed. `time/tlim=10` is **code time**, corresponding to `1e-6 s` since `hydro/time_unit=1e-7 s`. The cold case reaches that limit in 175 steps; the hot case needs 785 because the unchanged CFL caps later prescribed steps. Both runs have one converged nonlinear status per step and fixed radiation energy. The inputs, high-precision histories, and compressed logs are in [inputs](inputs), [histories](histories), and [logs](logs).

The solver uses `R_gas=8.3144621e7 erg mol^-1 K^-1` (`src/fld/fld.cpp`), while the former reference reader and test PGen temperature diagnostic used `8.31451e7`. [coupling.py](coupling.py) evaluates the analytic ODE with the **solver's** gas constant. The resulting equilibrium is `7.0479349588e7 erg cm^-3`. At `1e-6 s`, the cold/hot relative distances to equilibrium are `1.05e-11` and `9.56e-10`. The hot first-step relative analytic error remains `1.284`; it is an actual transient error, although every implicit step converges. The original first step agrees; thereafter the current source applies the geometric increase one step earlier than the archived run. At matching *physical times* through the old `2.48579e-8 s` end, the maximum gas-energy difference is `5.75e-6` cold and `2.68%` hot. The latter occurs at `2e-11 s` and falls below `8.3e-5` for `t >= 1e-8 s`. The new trajectories are the source-matched candidates. The analytic tail beyond about `5e-7 s` has a proven double-precision deviation from equilibrium below `2e-14`; the CSV uses this equilibrium value through `1e-6 s`.

## Marshak wave

The saved `z_max=5 cm, N=256` and `z_max=7.5 cm, N=384` runs have the same `dx=0.01953125 cm`, `delta_tau=3e-4`, 1000 cycles to `tau=0.3`, and the same ghost-cell Robin left boundary (`native_marshak_left=false` in the follow-up, the original default in the first run). They differ in outer domain length and cell count. The follow-up source adds optional native-face and timestep controls, but these are disabled or set to the original defaults in this pair. The original source/binary SHA-256 are `9997fd7fdb2ee110501867cff3f722af6b5c1ebb89cfb83e50612633ca40f9dd` / `2ea3d6611b2db04616b0baf88471a68d638237dd4c4524cf116c3fe3fc1ba878`; the extended source/binary SHA-256 are `e52031e38941e701286340ca9171aee02d5e82fd95cbb0ebdf21807f31c787e1` / `a9426e8cf9b01b6082155039875a9af179f12fadaf63cc4406faf7896f81a490`. Both original input files and extracted profiles are included.

At the original last-cell coordinate, numerical/analytic `u,v` are `0.10871,0.12097` in the 5 cm box and `1.00899,1.02088` in the 7.5 cm box. Thus the short-box cold tail is a finite outer-boundary effect. The manuscript Codex can overlay the two domains on the existing `chi` interval using [marshak_overlay.csv](marshak_overlay.csv); [marshak.py](marshak.py) generates a preview.

## Thermal wave

The matched diagnostic pair uses the same frozen base source plus the **test-PGen-only** [ghost-opacity and cell-average initialization patch](thermal_pgen_diagnostic.patch), without changing the solver or the publication branch. Patch PGen SHA-256: `a3455b99dbfbd002d2d0c1f96c545b79731c69f1d97c2142445b9da4563463c3`; executable SHA-256: `40be0a20c4449014b5ee1d7d4e0a875d72806138a6aed09701d3091158856d7c`. The uniform `64^3` and root `32^3` one-level AMR grids have finest `dx=6.25 cm`, identical `t_init=1e-6 s`, elapsed time `1e-7 s`, idealized heat capacity, Planck opacity `1e6 cm^-1`, **Rosseland floor `0.01 cm^-1`**, ambient 1 K, fixed limiter `1/3`, and `dt=1e-9 s`. Both initialize gas and radiation energies as 5-point tensor-quadrature cell averages. [thermal.py](thermal.py) compares them to a 7-point cell-average similarity reference and exports radial shell values.

The uniform result has a 10 K shell front at `60.7543 cm` versus `61.2201 cm` for its cell-averaged similarity reference, contrast L1 `0.003403`, and maximum relative total-energy drift `5.72e-15`. The AMR diagnostic yields identical saved temperatures to the uniform solution on every AMR leaf after volume restriction, with the same front and L1 and maximum energy drift `3.23e-15`. The refined region contains all nonambient material: the nearest coarse cell center is `106.6 cm` from the origin, and the maximum coarse-cell temperature is 1 K. Thus this pair compares resolution and initialization cleanly but does **not** exercise a nonzero flux across an AMR interface.

**Adoption blocker.** The frozen source rejects thermal-wave AMR before evolution because its conservative multilevel operator is qualified only for Test C and Mach 5. The AMR diagnostic above required `ATHENA_NRFLD_LEGACY_INTERFACE=1`, which the source labels an unvalidated nonconservative path. The ghost-opacity fix and cell-average initialization also have not been integrated into the publication source. Consequently the AMR file should not yet replace Figure 5 as a fixed-source production result. The code integration owner needs to review the PGen patch and select/qualify a supported AMR path; a source-specific rerun is then required. The existing uniform data and test-specific diagnostic quantify the intended figure and narrow the remaining work. No physical opacity floor was changed.

## Shock tube

The corrected N1024 full-layout result is the completed XD job `356104` at `t=0.1`, using the frozen `src/` tree above and binary SHA-256 `744394db47054ddaf63d28e3a6e24dfd2a04b6d02e1a0a496f192cd618cc804b`. Its original simulation used the [checkpoint input](../fld_error_analysis_20261204/logs/wor119_fld_baseline_checkpoint.input), whose only change from the baseline input is periodic restart output. The two new low-resolution calculations use exactly the same frozen `src/` tree, ideal-gas/opacity/limiter/CFL/solver parameters, `32^3` MeshBlocks, and cubic cells, with `N=64,128` and correspondingly homogeneous transverse extents `32/N`. Local binary SHA-256 `dcb7a93dac700b7ad89cf0bef6427316ab6876b57a3e6ec54409a879874a6b21`. Each simulation reaches `t=0.1` and its saved `prim` slice is converted to physical density, velocity, total pressure, and radiation energy in [shock.py](shock.py). The archived Rad-EoS N4096 profiles provide the reference at each resolution. Relative L1 values and hashes are in [shock_metrics.json](shock_metrics.json); the extracted CSVs are ready for Figure 7.

| FLD cells | Density L1 | Velocity L1 | Total-pressure L1 | Radiation-energy L1 | Strict Newton steps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.10041 | 0.03805 | 0.01678 | 0.02141 | 1331 |
| 128 | 0.06107 | 0.01918 | 0.00906 | 0.01304 | 2666 |
| 1024 | 0.00908 | 0.00206 | 0.000974 | 0.00171 | 21372 |

The corrected series improves monotonically in all four metrics. In particular, the corrected N1024 velocity L1 is 0.206%, whereas the older N1024 result was 1.142% under the same reference convention. The three selected `prim` HDF slices and the Rad-EoS comparison tables are included in [hdf](hdf) and [reference](reference). The complete N1024 checkpoint-chain provenance remains in the [earlier audit](../fld_error_analysis_20261204/README.md); its final segment log is copied here.

## Closed box

The selected corrected-source run is the archived 28-step `8^3` single-block periodic box, RK2, CFL 0.2, fixed limiter `1/3`, and strict FGMRES/Newton settings in [closed_box.input](inputs/closed_box.input). The effective command overrides `time/tlim=1` and `time/nlim=1000`; the actual run stops at code time 1 (`5.29423e-8 s`). It uses frozen source `07a56f059cef8e60bbd9589ed574e3636e6fc353`, `src/` tree `746a47b858197419a21ad9662da3c6f3a92b5487`, binary SHA-256 `2b8d944ad406998c51832971841ac7338026b67ac845f1f1bf51da4461b81a36`. [closed_box.py](closed_box.py) recalculates conservation from the `%.16e` history with Decimal arithmetic. Final relative changes are `+1.875e-16` in mass and `-2.521e-15` in gas-plus-radiation total energy; history maxima are `7.583e-15` and `7.563e-15`, respectively. This is the result to use in the paper.

## Reproduction

Run `python3 doc/fld_paper_verification_20261205/{coupling,marshak,thermal,shock,closed_box}.py` from this worktree root. The scripts require NumPy, h5py, Matplotlib, and the retained raw HDF locations for thermal and shock. Histories, effective inputs, and compressed logs are bundled here. Figure PDFs are previews of the numerical data; the manuscript Codex owns the final panel typography and TeX. The publication `src/` tree and all defaults remain unchanged.
