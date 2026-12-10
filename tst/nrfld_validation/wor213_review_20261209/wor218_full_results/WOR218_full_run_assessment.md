# WOR-218: source-matched Mach 5 refinement, full runs (2026-12-10)

## Run identity and numerical health

The source-matched N4096 and N8192-equivalent runs both reached the original physical endpoint, `t=0.04 s`, on XD2000. The execution source is commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`, binary SHA-256 `23b050eb8f895717751d95086998b8c7dfcfb622ac2dd4196b41059f9e111ad3`. Both used the same physics, CFL, native Newton–FGMRES+MG solver, and nominal `1e-8` Newton/true linear residual targets. The inputs and Slurm scripts are versioned beside this report; their SHA-256 values are recorded in `WOR218_mach5_feasibility.md`.

| Case | Slurm job | XD allocation | Exit | Physical time | Finest dx | Physical Newton solves | FGMRES calls | Max nonlinear max norm | Max true linear relative residual |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| N4096 | 359726 | 2 nodes, 128 ranks, M-large-a, 3:46:52 | 0:0 | 0.0399999991 s | 1.46484375 cm | 73,050/73,050 converged | 146,100 | 9.24e-9 | 9.99949e-9 |
| N8192 | 359738 | 4 nodes, 256 ranks, M-large-a, 4:01:11 | 0:0 | 0.0399999991 s | 0.732421875 cm | 145,728/145,728 converged | 291,456 | 4.13e-10 | 9.99989e-9 |

The complete stdout reducers found no linear target violation, relaxed acceptance, backup event, or fatal line. The N8192 job resumed at cycle 400 from a validated pilot restart, so its reported physical Newton count excludes that initial pilot segment. Both final primitive slices have finite, positive density, gas pressure and radiation energy. The N4096 minima are `5.45887e-13`, `0.00453878`, and `7.56571e-7`; N8192 has the same positive minima to the displayed precision. The final slice SHA-256 hashes are in `wor218_full_comparison.csv`. Slurm's job-step `MaxRSS` is an aggregate step record, not peak RSS per rank: 11,692,332 KiB (N4096), 12,805,124 KiB (N8192). HDF output stores single-precision fields although the solver ran in double precision.

## Accuracy and stationarity

The comparison uses the independent steady radiative-shock reference `tst/nrfld_validation/reference/radiative_shock/mach5_semianalytic.csv`. The scripts register the shock by the density midpoint, sample the reference as finite-volume cell averages at each resolution, and fit a subcell phase before computing the local temperature error. This registration follows the WOR-208 phase/cell-average audit; it is distinct from a 900 K temperature registration. The accompanying figure also shows the continuous point reference for orientation.

At the single final snapshot, the N4096 gas-temperature peak is 1052.57 K versus a phase-matched cell-averaged reference peak of 1063.88 K (11.31 K gap). N8192 has 1054.99 K versus 1057.45 K (2.46 K gap). The local spike-normalized L1 error is **0.0398 at N4096 and 0.0424 at N8192**. The spike-excess integral is 937.36 versus 950.63 K cm at N4096 and 945.94 versus 965.07 K cm at N8192. Thus the final-snapshot peak gap improves, while the local profile/integral error does not monotonically improve.

The result is also not stationary enough for a spatial-convergence claim. In the final `0.038–0.04 s` history window, N4096 Tmax spans 1041.05–1052.57 K and N8192 spans 1050.82–1085.79 K. Across the last six saved profiles, the local L1 ranges are about 0.0398–0.1068 and 0.0309–0.0555, respectively. These temporal changes and subcell phase sensitivity are material compared with the resolution difference. **Do not adopt N8192 as proof of converged Mach-5 spike accuracy or change the current paper claim.** The healthy full runs are valid numerical data and support a qualified discussion of the unresolved narrow spike.

## Reproduction and storage

Run `wor218_phase_audit_reused.py` for each full-run output directory and then `wor218_plot_full.py` with those directories and the semi-analytic CSV to regenerate `wor218_n4096_n8192_interim.pdf` and `wor218_full_comparison.csv`. `wor218_reduce_full_log.py` regenerates the log summary JSON from each full stdout. The comparison PDF is an interim diagnostic figure, **not a paper-adopted verification figure**.

Raw XD directories:

- `/work/mizutaniks/wor218_n8192_20261209/output/full_n4096_control_job359726`
- `/work/mizutaniks/wor218_n8192_20261209/output/full_n8192_from_c400_job359738`

The compact local copies of HDF/HST, inputs, Slurm records, and resources are `/home/kosuke/simulation/wor213_runs_20261209/full_n4096_control_job359726` and `/home/kosuke/simulation/wor213_runs_20261209/full_n8192_from_c400_job359738`. The complete stdout and restarts remain on XD. `slurm_sacct.txt`, the reduced log JSON files, the per-case phase JSON files, comparison CSV, and interim PDF are beside this report. The raw stdout SHA-256 values are in the log summary JSON.

The compact results and scripts are mirrored at `dropbox:AstroResearch/FLD_Paper_WOR213_Review_20261209/paper_artifacts/WOR218_full_20261210/`. A compact HDF/HST/input/Slurm/resource bundle is `dropbox:raw_packages/wor218_full_20261210/wor218_full_compact_receipts_20261210.tar.gz`, SHA-256 `d20e0330cbce6d864f7a4e136a91294a2e87859545036b3d6e2103debfbb3deb`.

Further continuation can be considered only if a steady-state criterion and adequate output cadence are set first; the present finished runs do not justify an unqualified convergence figure.
