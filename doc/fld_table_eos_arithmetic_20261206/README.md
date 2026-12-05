# Table-EOS FGMRES arithmetic audit (2026-12-06)

## Decision

The earlier WOR-92 investigation already identified finite-precision loss
when the FGMRES correction is stored in a `Real` (`double`) solution vector.
This is still present after PR #9, PR #10 and the conservative-AMR default
were integrated. The publication fork's integrated source is
`b0d2e650edeb88da7b17d9cd8ff66f60726f8a70`, with `src/` tree
`4cf09699fae97b59dc11dfa9455789a5e0ea4103`. A strict fresh table-EOS
start still stops at a true relative residual `4.2746961004e-8` against its
`2e-8` target. It is not a new regression caused by those merges.

The new diagnostic controls show that forming each restart update from a
single extended-precision accumulator improves this to `3.7217914390e-8`
but does not pass. Retaining the correction as a high/low pair makes the
**internal** residual `1.9877967825e-8`; rounding that same pair to the
`double` correction actually stored by the solver leaves
`2.9326652811e-8`. Therefore the split trial's process exit status is **not**
a valid strict-solve success: its stopping test refers to a different state
from the one supplied to Newton. The diagnostic source must not be merged as
a solver fix. Its single Newton step converged in two iterations, but that
does not repair the inconsistent strict linear-solve claim.

![Matched arithmetic comparison](comparison.png)

| Matched 4-rank first step | Second solve iterations | Internal residual | Residual of stored double correction | Strict `2e-8`? |
| --- | ---: | ---: | ---: | --- |
| Current double update | 300 | `4.27469610e-8` | `4.27469610e-8` | No |
| One `long double` accumulator across restarts, cast to `Real` | 300 | `3.72179144e-8` | `3.72179144e-8` | No |
| High/low split in residual evaluation | 204 | `1.98779678e-8` | `2.93266528e-8` | No |

In the second solve, the low component has norm only `4.32794e-17` times
the high component's norm, yet `||A x_low||/||b|| = 2.15253e-8`. The diffusion
operator amplifies a correction component near double representation error to
the scale of the requested normwise tolerance. This quantitatively explains
why the high/low internal pass disappears on storage. The exact residual of
the stored double correction was recomputed with the current operator.

## Historical controls and interpretation

The [WOR-92 roundoff report](../../tst/nrfld_validation/wor92_roundoff_mechanism_20261107.md)
already tested Kahan basis accumulation (`3.88164e-8`) and a one-cast
`long double` restart update (`3.16224e-8`) on its earlier 2-rank source;
neither met the same strict target. Its uniform-grid control had all
262,144 active cells unchanged by a requested `2.0e-18` correction, while
the projected residual was `6.53e-11` and the stored-vector residual
`9.12e-8`. Larger restart widths through 300 and iteration limits through
600 were tested separately on the integrated default-on source and did not
solve this fresh table state; see the
[restart report](../fld_fgmres_restart_release_20261205/README.md).
The evolved cycle-2400 restart in the publication archive is a different
state and passed its historical strict gate. These outcomes are compatible.

The Schur matvec is already using the optional flux-difference form in this
input. A fixed Rosseland-opacity control passed in the earlier audit, but
replacing the table opacity would change the physics and is not an acceptable
solver remedy. The new split experiment isolates the loss at the final
double representation, beyond Hessenberg arithmetic or FGMRES restart size.
It does not prove that no specially selected double vector could ever meet
the normwise target; it shows that ordinary rounded updates, extended
accumulation and a rounded high/low solution do not.

## Cost and code decision

The cheapest arithmetic change tested here is extended accumulation: one
`long double` value per active cell, with no extra matrix-vector product.
It misses the target and is rejected. The split method adds one `Real` low
vector, one operator application per restart and diagnostic reductions. A
correct production implementation would have to carry that low component
through correction boundary exchange, Newton updates and the physical
radiation state, then evaluate convergence on the state actually stored by
the time integrator. Merely changing the FGMRES stop condition would be
misleading. That larger precision change is not justified by this one
application and is **not** integrated.

A mathematically grounded alternative is to specify a backward-error or
state-error convergence criterion at the representable precision, with the
actual AMR ghost-interpolation rows included. This would change the solver
contract, so it needs separate same-state Newton, conservation and adaptive
regrid validation before becoming a default. It is not equivalent to claiming
the original `2e-8` normwise criterion was met. The existing explicit
`fgmres_roundoff_cap` remains available for the documented 30-cycle pilot,
but no new cap or solver default is introduced here.

## Exact reproduction

All three controls used one binary SHA-256
`e73d74ad9860ddb06ebb6e1cb6af608497c986a45e232bae01ed3d08e48143ee`,
the same [effective input](input.used) SHA-256
`d4bac7961aa7070c92f712f33c3e9f2354f65420397c716de9f66dab2b5cdc4a`,
four MPI ranks, root `32^3`, adaptive AMR, Tomida table EOS, Semenov opacity,
CFL `0.3`, FGMRES restart `40`/maximum `300`/two MG V-cycles, and no
precision floor or roundoff cap. The first time step is `31.114819909` code
units. The input contains the local table paths; verify the table files before
reproduction elsewhere. Binaries were built with:

```sh
python3 configure.py --prob=protostellar_core_fld --coord=cartesian \
  --eos=general/eos_table -b --grav=mg -nrmgfld --flux=hlld_fld \
  --nscalars=1 -hdf5 -mpi
make -j12
```

The [compressed diagnostic patch](diagnostic.patch.gz) applies to the integrated source
commit above. In a new, isolated worktree, apply it with
`gzip -dc diagnostic.patch.gz | git apply`, then run the three modes
with `env -u ATHENA_WOR92_EXTENDED_ACCUMULATOR -u ATHENA_WOR92_SPLIT_CORRECTION`,
`env ATHENA_WOR92_EXTENDED_ACCUMULATOR=1`, or
`env ATHENA_WOR92_SPLIT_CORRECTION=1`, respectively. For each mode, use a
fresh output directory and `mpirun --oversubscribe -np 4 bin/athena -i
input.used -d OUTPUT_DIR`. The complete compressed logs and binary hashes
are in [artifacts](artifacts/); the uncompressed logs and HDF fields remain
under `/home/kosuke/simulation/fld_arithmetic_trials_20261206/`.
`python3 analyze.py` regenerates [results.json](results.json),
[results.csv](results.csv) and the comparison plot. The baseline and extended
controls intentionally end with a strict-solve fatal error; the split mode
exits zero but fails the stored-correction criterion, as explicitly checked
by the analysis script. The diagnostic patch is archived evidence only.
