# Conservative NR-FLD AMR default: qualification record (2026-12-05)

This branch is an independent follow-up to `58762fbb865db9d5fbfbb25203d678bc44ef6413` (the bounded tangential-reconstruction candidate). The only production-source edit is in `src/fld/fld.cpp`: on multilevel Cartesian, cubic meshes the conservative common-face operator is selected by default for all problem generators. The existing equation, limiter, coefficient-sharing, Jacobian and regrid guards remain. `ATHENA_NRFLD_LEGACY_INTERFACE=1` remains a diagnostic A/B override. No paper TeX/figures or publication branch was changed. This branch is prepared for the author's separate integration decision.

## Decision

**Default-on is supported for the tested Cartesian, cubic-cell configurations.** The common-face operator removes a demonstrable coarse/fine energy leak in a periodic closed box. Static AMR and dynamic regrid completed across radiation-only, coupled hydro, MHD+gravity, table EOS/opacity, and a user-boundary convection configuration. This is a code-path qualification, not proof that every physical problem or solver tolerance converges. The table-EOS collapse required its documented bounded-inexact linear tolerance; a larger FGMRES restart alone did not solve that case. Strong shock-tube runs used the existing backward retry on both AMR and uniform grids.

The guard still rejects non-Cartesian grids, noncubic cells, numerical-difference Jv for coupled solves, unfrozen variable-limiter coefficients, and other unsupported combinations. The noncubic control was rejected by the FLD guard; without it, the current Athena++ Multigrid stops with `The cell size must be cubic.` (see both logs in `artifacts/rect_testc_amr`). This is an implementation limit, independent of the physical FLD/grey approximation.

## Controlled results

| Configuration | Run | Outcome |
| --- | --- | --- |
| Coupled periodic closed box, static AMR, 32³ root / 8³ blocks, 8 cycles, 4 ranks | `closed_box_amr` | 8 strict Newton convergences; volume-weighted mass and gas+radiation energy maximum relative drifts both `4.44e-16` (from full-precision history). |
| Same input, 12 ranks, final source text | `closed_box_final_source` | 8 strict Newton convergences; maximum mass drift `8.88e-16`, energy drift `2.22e-16`. |
| Same input with `ATHENA_NRFLD_LEGACY_INTERFACE=1` | `closed_box_legacy` | Final total-energy drift `-7.09692377e-5`, while box mass remains at roundoff. The common-face flux is causally relevant. |
| Variable-limiter coupled shock tube, static AMR interface at the initial shock, 12 cycles, 4 ranks | `shock_tube_amr` | No fatal failure or nonfinite state; 12 accepted backward retries. Matched fine *spatial* resolution uniform control also required 12 retries. The runs have different CFL time steps, so they are not an accuracy pair. |
| Ideal-gas MHD+gravity protostellar core, static AMR, 3 cycles, 4 ranks | `protostar_ideal_amr`, `protostar_ideal_amr_strict` | All 3 steps converged even with `nr_threshold=1e-8`. |
| Same core, adaptive AMR | `protostar_ideal_adaptive` | All 3 steps converged; 56 blocks created, 120 final. |
| Restart from all-coarse seed with Jeans regrid enabled | `protostar_regrid_seed`, `protostar_regrid_refine` | 56 blocks created on continuation; all steps converged; mass stayed near `6.84832255e11` code units to about `5e-15` relative. |
| Table EOS + Semenov opacity, adaptive AMR, 3 cycles | `protostar_table_default`, `protostar_table_restart80`, `protostar_table_inexact_only` | Strict target `2e-8` stopped at 300 iterations (`4.27e-8` residual). Restart 80 alone stopped at `5.39e-8`. With only `ATHENA_WOR92_INEXACT_STAGNATION_RATIO=0.9` and `ATHENA_WOR92_INEXACT_TRUE_CAP=1e-7`, all 3 steps converged and 56 blocks were created. |
| Same table physics and solver, 30 cycles, 12 ranks | `protostar_table_30cycle` | All 30 Newton steps converged; 61 FGMRES solves, maximum 228 iterations and accepted relative residual `9.75e-8`, below the `1e-7` cap. 56 blocks created, 120 final; no opacity-domain or negative/nonfinite table result. Final HDF density, pressure and radiation energy are all positive and finite. |
| Ideal-gas convection + opacity table + mixed-frame transport, periodic horizontal and user vertical boundaries, static AMR reaching the top boundary, 2 cycles, 4 ranks | `convection_amr` | Default conservative path, both steps strictly converged; no opacity-domain, negative or nonfinite table evaluations. This is a smoke test, not a replacement for 96/48 km production runs. |
| Rectangular Cartesian Test C, `dx1:dx2:dx3=1:2:0.5` | `rect_testc_amr` | Expected rejection by cubic-cell guard. |

The closed-box plot [PDF](closed_box_energy.pdf) / [PNG](closed_box_energy.png) shows the A/B energy budget. Values and solver statuses are in [results.json](results.json); archived exact inputs, histories, run logs and binary hashes are under [artifacts/](artifacts/). `scripts/analyze.py` regenerates the JSON, plot and archived-file hash [manifest.json](manifest.json); `scripts/validate.py` checks the hash manifest. Large HDF fields remain in `/home/kosuke/simulation/nrfld_amr_default_runs_20261205`, except the final 30-cycle table primitive field archived here. The source SHA is the commit containing this report, recorded in the final handoff and Linear link; the base commit is above. Binaries were built from this branch during qualification. `closed_box_final_source` exactly matches the final source text. The other positive cubic-cell cases differ from the final source only in the cubic guard or an error message, which cannot alter their numerical path.

## Reproduction

Use [scripts/reproduce.sh](scripts/reproduce.sh) for the closed-box A/B and 30-cycle table control. For the other cases, use the `configure = ...` line in each `input.used` and add `-hdf5 -mpi`, then `make -j12`. Run `mpirun -np 4 bin/athena -i input.used` in a fresh directory; use `mpirun --oversubscribe -np 12` for the 12-rank cases on a workstation with fewer allocated slots. The table-EOS cases need the table paths recorded in their inputs. For `protostar_table_inexact_only`, export exactly `ATHENA_WOR92_INEXACT_STAGNATION_RATIO=0.9` and `ATHENA_WOR92_INEXACT_TRUE_CAP=1e-7`. The legacy A/B needs `ATHENA_NRFLD_LEGACY_INTERFACE=1`. The no-environment default is shown by `[NRFLD_INTERFACE_MODE] path=conservative selection=supported_default` in each qualifying run. Cases with `FATAL ERROR` in the table are intentional negative controls; they must not be counted as passed convergence tests.

## Scope and remaining conditions

- The PR #9/#10 thermal-wave Test C and Mach 5 controls remain the direct evidence for those verification cases. This report adds generic problem-generator coverage; it does not change paper-selected uniform/AMR data.
- The table-EOS tests use the specified bounded-inexact cap. They check the conservative path and regrid but do not establish strict linear convergence.
- A single shock discontinuity did not permit strict Newton convergence at these settings; both AMR and uniform accepted the same type of existing robust retry. Users should monitor `[NR]` and `[LINEAR_FGMRES]`, especially with strong shocks or steep opacity tables.
- Noncubic cells and curvilinear grids are not supported by this default path. Supporting them would require separate Multigrid and geometric-operator work, outside this publication qualification.
- No long solar or protostellar production trajectory has been rerun. Existing publication applications and physical conclusions are unchanged by this branch until the author's integration and regression pass.

## Longer table-EOS adaptive run

The 30-cycle control keeps the 3-cycle physics and solver parameters, changes `nlim` to 30 and reduces only HDF/restart output frequency. It uses 12 MPI ranks and the same two bounded-inexact environment settings. It reached code time `8.2990212035e2` with 30 converged Newton steps, 56 blocks created and none destroyed. The final HDF at cycle 30 has finite `rho` in `[0.0417402, 7.79732]`, `press` in `[0.0202250, 3.77864]` and `Er` in `[0.2893343, 0.2893346]` (code units). These float32 HDF ranges check positivity and finiteness; the short-format HST mass column does not resolve roundoff-scale conservation and should not be used as such.
