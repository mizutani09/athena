# Table-EOS FGMRES with a plain `1e-7` target (2026-12-06)

## Result and recommended setting

On the integrated paper-distribution `src/` tree
`4cf09699fae97b59dc11dfa9455789a5e0ea4103`, the fresh Tomida-EOS and
Semenov-opacity adaptive-AMR calculation completed **100 physical cycles**
using ordinary FGMRES true-residual convergence with
`nrfld/fgmres_threshold=1e-7`. No `fgmres_roundoff_cap`, precision floor or
`ATHENA_WOR92_INEXACT_*` environment gate was enabled. All 100 Newton steps
converged; all 256 linear solves satisfied their independently recomputed
true-residual target. This supports a plain `1e-7` target for this tested
table-EOS configuration. It does **not** establish a universal safe target
for every table, mesh or later collapse state.

![True linear residuals through cycle 100](linear_residuals.png)

| Quantity | Measured value |
| --- | ---: |
| Physical Newton updates | 100/100 converged |
| Linear solves / total FGMRES iterations | 256 / 6159 |
| Largest true linear relative residual | `9.9446958431e-8` |
| Largest accepted Newton `final_max` | `9.7840619584e-6` (target `1e-5`) |
| Roundoff, precision-floor or inexact acceptances | 0 |
| Mesh at cycle 100 | 120 blocks; 56 created during first 30 cycles |
| EOS/opacity lookup diagnostics | zero out-of-domain, clamped, negative, zero or nonfinite results in every segment |
| Final cycle-100 `rho`, `press`, `Er` | positive and finite in all saved cells |

The 100 cycles were saved in three segments: 0–30, 30–83 and 83–100.
The second segment reached the input's original `tlim=2100` at cycle 83;
only `tlim` was raised to `10000` for the final segment. Two zero-iteration
Newton records occur while loading restarts and are excluded from the
100 physical updates. The cycle-100 field was written from the final restart
without advancing another step. Its density range is
`[0.0264354, 39034.5]` in code units, pressure `[0.0147724, 29183.8]`,
and `Er` `[0.515428, 1.63565]`.

## Same-binary comparison with the earlier cap run

The direct-target and earlier roundoff-cap controls use **identical binary**
SHA-256 `61f4ade67c927357e5278cee37e075df5ee220528fb61406787a0fa20d976891`.
The first 30 cycles have the same physics, CFL, initial state, mesh,
FGMRES restart 40, maximum 300 iterations and two MG V-cycles. Only the
linear acceptance inputs differ: direct `fgmres_threshold=1e-7` without a
cap versus target `2e-8` with `fgmres_roundoff_cap=1e-7`.

| First 30 cycles | Plain `1e-7` | Old target `2e-8` + cap `1e-7` |
| --- | ---: | ---: |
| Newton steps converged | 30/30 | 30/30 |
| Linear solves / FGMRES iterations | 71 / 3479 | 61 / 3394 |
| Largest true linear residual | `9.94470e-8` | `9.17909e-8` |
| Roundoff-cap acceptances | 0 | 25 |
| Final MeshBlocks | 120 | 120 |
| Code time at cycle 30 | `830.21927` | `829.88738` |

The AMR block levels and logical locations at cycle 30 are identical.
The final HDF primitive fields have RMS relative differences (normalized by
the cap-run RMS) of `3.17e-4` for density, `3.16e-4` for pressure and
`1.78e-5` for radiation energy. The code-time difference is `0.33189`
(`0.0400%`), so these are trajectory differences rather than a same-time
estimate of solver error. Both runs had positive finite final fields. There
is no evidence here that the more complicated cap policy improves the
physical result for this initial 30-cycle interval.

## Provenance and reproduction

Execution source commit `78f09f92bdd3ca204e02cf569224dd68df27b52a`
has the exact `src/` tree above. The binary was configured with
`--prob=protostellar_core_fld --coord=cartesian --eos=general/eos_table -b
--grav=mg -nrmgfld --flux=hlld_fld --nscalars=1 -hdf5 -mpi` and built using
GNU `mpicxx -O3`. Each segment ran on 12 local MPI ranks. The Tomida EOS
SHA-256 is `742a3456923d4c7056c3705accbcc793af3e0c79408a2f597a0cd9271b13ba43`;
Semenov opacity SHA-256 is
`6c42445452bca6aeca1253f31ab049b2ff107dea3601f946b4c61c93db022f94`.
The tables remain external assets, outside this public code tree.

Exact effective inputs, compressed logs, binary/source hashes, short-format
histories and cycle-30/100 primitive HDF fields are under [artifacts](artifacts/).
The reference cap run's input, log and final field are copied here from the
earlier [restart audit](https://github.com/mizutani09/athena/blob/d72423e20d32f118019cc7430b21f5e56c45d55f/doc/fld_fgmres_restart_release_20261205/README.md).
The full-size restarts remain in
`/home/kosuke/simulation/fld_threshold_1e7_plain_20261206/`; the final
cycle-100 restart SHA-256 is
`fe50dfefd1e74e60d6c069cf548d5dd5336a6d5254895f29b5d520f8eb512195`.
Run `python3 analyze.py` to regenerate [results.json](results.json) and the
plot from archived artifacts. Local table paths in the input must be changed
on another machine, preserving the recorded table hashes.

The current source retains the opt-in cap code for historical run
reproducibility, with its default OFF. The selected table-EOS example and
recommended user setting can omit it entirely. No new stopping feature or
solver source change is needed for this measured configuration.
