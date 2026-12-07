# WOR-202: adaptive backward-error retry for native NR-FLD

This note records the independently staged implementation on
`codex/wor202-adaptive-backward-fallback-20261204`, based on the WOR-114 paper
candidate `53bf2ee178cc50754decdc6cc4b51e928141f2c1`. It extends the
[WOR-202 read-only convergence audit](https://linear.app/work-on-fld/document/wor-202-native-nr-fld-convergence-audit-and-method-specification-2026-ccaabd38a35c).
WOR-203 interpolation changes and external solvers are outside this branch.
The publication candidate remains unchanged until the WOR-114 code decision.

## Equations and stopping tests

In a coupled cell, the implicit equations are

\[
F_g=(e_g-e_g^0)+\Delta t(S-M),\qquad
F_r=(E-E^0)-\Delta t(S+D-M),
\]

where \(e_g\) and \(E\) are gas and radiation energy densities, \(S\) is
exchange, \(D\) is discrete flux divergence, and \(M\) is the implemented
mixed-frame term. Newton eliminates the local gas correction to solve the
radiation Schur system \(A\delta E=b\). Its nonlinear acceptance still
measures both \(F_g\) and the exchange-cancelled row
\(F_t=F_g+F_r=(e_g-e_g^0)+(E-E^0)-\Delta tD\).

Each raw row is divided by a local scale. In the ordinary test,

\[
s_g=\max\{|e_g-e_g^0|+\Delta t(|S|+|M|),|e_g|,|e_g^0|,10^{-30}\},
\]

\[
s_t=\max\{|e_g-e_g^0|+|E-E^0|+\Delta t|D|,
|e_g+E|,|e_g^0+E^0|,10^{-30}\}.
\]

The radiation-only row uses its transient, exchange, diffusion and mixed
terms, floored by the current/old radiation energy and \(10^{-30}\). The
volume-weighted combined \(N_2\) and cellwise \(N_\infty\) of these
dimensionless rows must both be finite and at most `nr_threshold`. This is an
absolute threshold on normalized rows, not a fraction of the first Newton
residual. The gas row is included separately, so large radiation energy
cannot hide it by itself.

When `backward_error_convergence=true`, the gas score can use the smaller of
\(|F_g|/s_g\) and
\(|F_g/J_{gg}|/\max(|e_g|,|e_g^0|,10^{-30})\). The radiation/
total row can use the smaller assembled-matrix row backward error. Its
diffusion scale uses the sum of absolute face contributions rather than the
absolute net divergence. These are convergence scores; the raw nonlinear
equations and Newton Jacobian are unchanged. A small backward score means a
small perturbation of the discrete row or state could make the iterate exact.
It does not diagnose floating-point roundoff as the unique cause of failure.

The MG solver monitors its internal multilevel residual with a relative RHS
norm and a `1e-30` denominator floor. FGMRES+MG uses MG as a right
preconditioner and accepts against a *recomputed* Schur residual
\(\rho=\|b-Ax\|_2/\max(\|b\|_2,\mathrm{Real}_{\min})\); the Givens residual
inside a Krylov cycle is only an estimate. For an exact zero RHS and zero
initial correction, the initial FGMRES residual is zero and no Krylov cycle
is needed. `fgmres_threshold` is a relative target, with no general absolute
threshold. The Krylov norm is an unweighted Euclidean norm; Newton and MG
use volume-weighted norms on AMR. Optional bounded inexact/precision-floor
inner accepts remain separate from outer Newton acceptance.

## New retry policy and parameter values

| Input | Default | Meaning |
| --- | ---: | --- |
| `backward_error_convergence` | `false` | Apply backward scores from the first Newton evaluation. |
| `nr_backward_stagnation_retry` | `true` | Enable one automatic full-step retry for native MG or FGMRES+MG with a positive Newton tolerance or automatic zero-threshold control. It is inactive when the preceding option is already true and in fixed-count mode. |
| `nr_backward_stagnation_ratio` | `0.95` | An accepted Newton step is slow if \(N_{2,k}/N_{2,k-1}\ge0.95\). |
| `nr_backward_stagnation_count` | `2` | Consecutive slow accepted steps before retry. Must be at least two. |
| `nr_threshold` | required or fixed-count mode | Both outer norms must pass; the fallback never raises this tolerance. |
| `failure_policy` | `abort` | Retained if the retry or its acceptance gate fails. |

The pinned WOR-114 paper candidate and the historical run configuration
must be distinguished from this new branch:

| Control | Source default | Collapse-v2 effective input/environment | Solar 48 km input/runner |
| --- | --- | --- | --- |
| Linear solver | `mg` | `fgmres` + MG | `fgmres` + MG |
| MG mode/target/cycles | mode and target/cycles required | `MGI`, `1e-8`, `-1` | `MGI`, `0`, 10 |
| FGMRES target/restart/max/MG cycles | `1e-8` / 20 / 200 / 1 | `2e-8` / 40 / 300 / 2 | `1e-8` / 20 / 200 / 1 |
| Newton target/max iterations | target or fixed count required / 100 | `1e-5` / 128 | runner override `5e-6` / 100 |
| Relaxed L2/max acceptance | disabled | both `1e-5` | disabled |
| Backtrack count/factor/minimum scale | 4 / 0.5 / 0.05 | 20 / 0.5 / `1e-6` | defaults |
| Inexact inner cap/stagnation ratio | unset | `1e-7` / 0.9 by environment | unset |
| Backward scores from outset | false | absent from replay input; effective false | absent from replay input; effective false |
| Automatic backward retry | absent from pinned candidate | staged here, **not used in recorded publication run** | staged here, **not used in recorded publication run** |

The collapse restart and solar runner may inherit or override additional
values. Their exact effective input and solver log are needed for any final
Method table. Native Newton–Schur, MG and FGMRES+MG suffice for the paper;
Lis and other external solvers are not required.

The initial ordinary solve runs exactly as configured. If two accepted
updates reduce the combined \(N_2\) by at most 5% each, it stops without
committing and restarts the same implicit step from the old hydro/radiation
state with backward scores. A backtracking, stagnation or iteration-cap
failure also triggers this retry when the final gas maximum exceeds the
Newton target, the final ordinary total-energy maximum is within the target,
and the gas maximum is at least 100 times the total maximum. This second
condition handles a high-radiation case that exhausts line search after only
one accepted update. Linear solver failures, nonfinite rows, and unrelated
failures retain their previous handling. No timestep reduction is implied.

The retried solve must reach strict backward-score convergence. Before
commit, an independent gate requires every active gas and radiation energy
to be finite and positive and the *ordinary*, non-backward normalized raw
total-energy residual maximum to be at most `nr_threshold`. The latter is
recomputed from the exchange-cancelled row using the net diffusion scale.
The gate adds one ordinary defect recomputation, one active-cell positivity
scan, and four MPI reductions only after a strict backward-score accept;
ordinary solves use their original residual kernel. A fixed-radiation
gas-floor mode cannot pass this raw-equation gate. Success is logged as
`accepted_backward_retry` with `### WARNING` and a separate gate record.
Failure is `backward_retry_gate_failed` and remains uncommitted. This gate
checks a local discrete energy balance and positivity; global conservation
and application-level accuracy must still be verified by regression.
If early stagnation detection interrupted a potentially convergent ordinary
solve and the retry fails its strict test or gate, the driver runs that
ordinary solve to completion once with early detection suppressed. A
previously failed ordinary solve does not get this extra pass.

The existing `accepted_relaxed` thresholds, if set, do not bypass this gate
on a retry. A retry accepted only by relaxed tolerances is rejected. The
existing tangential-operator full solve retry, when enabled, runs first.

The complete step decision is: (1) form finite normalized gas and
total-energy rows, (2) solve the radiation Schur correction by configured MG
or FGMRES+MG, (3) accept a finite Newton trial if the combined L2 merit
decreases or both strict limits pass, otherwise backtrack with the configured
factor/count/minimum scale, (4) commit on strict ordinary convergence,
(5) on the specified slowdown or gas-dominated failure, restart once with
backward scores, (6) commit only if strict retry convergence and the
independent raw/positivity gate pass. Otherwise the configured failure policy
applies; `abort` remains recommended. The retry is a whole implicit solve
retry, not a timestep reduction. The existing `nr_max_iterations=100` default
and optional bounded inner inexact FGMRES cap are unchanged. No
Eisenstat–Walker forcing is implemented.

## Regression evidence

All new runs use the isolated source branch. Logs and output live under
`/tmp/wor202_adaptive_fallback_20261204` and
`/tmp/wor202_adaptive_amr_20261204`.
The closed-box build was configured with
`--prob=nrfld_advect_radiation_pulse -nrmgfld -hdf5 -mpi --cflag=-O3`.
The high-radiation case used
`inputs/radiation/athinput.nrfld_closed_box` with
`problem/initial_erad_temperature_factor=10` and `time/nlim=1`;
`linear_solver=mg` selected native MG for its matched test. The AMR gate was
`fgmres_amr_restart_validation.py --output-root /tmp --run-name
wor202_adaptive_amr_20261204 --max-cores 4 --timeout 600`. Collapse used
`athinput.protostellar_firstcore_tabular_v1`, its recorded environment,
2 MPI ranks and `time/nlim=1`; convection used the adiabatic
`athinput.simple_convection_lhllc_fld` with 16³ cells, eight cubic blocks,
2 ranks, FGMRES and `time/nlim=1`. ON/OFF comparisons changed only the
`nr_backward_stagnation_retry` parameter within each case.

| Case | Result | Newton / FGMRES | Accuracy and conservation |
| --- | --- | --- | --- |
| 8³ periodic closed box, initial \(E/e_g\approx1001\)–1177, fallback disabled | `backtracking_exhausted`, no committed step | 1 accepted Newton update; 2 linear calls | Ordinary gas max 1, total-energy max \(1.50\times10^{-9}\) at failure. |
| Same, automatic fallback | `accepted_backward_retry` | 20 Newton updates on retry | Backward gas max \(7.93\times10^{-11}\); raw total-energy max \(1.51\times10^{-16}\); mass drift \(2.22\times10^{-16}\), total-energy drift \(6.44\times10^{-15}\). |
| Same, backward scores from the outset | Strict `converged` | 20 Newton updates | Saved fields and double-precision history match the automatic retry; same mass/energy drift. |
| Same with 8 cubic blocks on 2 MPI ranks | `accepted_backward_retry` | 20 Newton updates on retry | MPI gate passes with the same raw total-energy maximum. |
| Smooth periodic box to \(t=10\), 277 steps, adaptive ON/OFF | All strict `converged`, no retry | Both have 539 FGMRES calls; identical Newton and FGMRES logs | Double-precision histories and saved fields match exactly; max mass drift \(8.66\times10^{-15}\), energy drift \(1.21\times10^{-14}\). |
| Native MG periodic box, 20 cycles, adaptive ON/OFF | All strict `converged`, no retry | Identical Newton records | Double-precision histories and saved fields match exactly; max mass drift \(7.55\times10^{-15}\), energy drift \(7.77\times10^{-15}\). |
| Native MG high-radiation box, one cycle | Adaptive ON: `accepted_backward_retry`; OFF: `backtracking_exhausted` | Retry takes 20 Newton updates | Raw total-energy max \(7.59\times10^{-17}\); mass drift \(2.22\times10^{-16}\), energy drift \(6.44\times10^{-15}\). |
| WOR-65 AMR regrid/restart, direct/split/1-rank/2-rank | Passed, no retry | Direct and 2-rank: 6 calls, 30 Krylov iterations each | Regrid occurs; restart and rank comparisons have zero relative L1/max field difference at saved precision, matching the pinned candidate. |
| Convection, 16³ grid/8 blocks/2 MPI ranks, one cycle, adaptive ON/OFF | Both strict `converged`, no retry | Both have 2 FGMRES calls and identical Newton/linear records | Double-history values and initial/final HDF5 field slices match exactly. This reduced-grid smoke test does not represent the production solar box. |
| Tabular-EOS/opacity first-core collapse, 32³ grid/64 blocks/2 MPI ranks, one cycle, adaptive ON/OFF | Both strict `converged`, no retry | Both have 2 FGMRES calls and 349 Krylov iterations; identical Newton/linear records | Double-history and saved HDF5 fields match exactly; gas-mass drift \(-3.22\times10^{-15}\). This is a one-cycle smoke test, not the AMR first-core trajectory. |

A trigger-path check temporarily set the stagnation ratio to `0.01` on the
277-step smooth closed box. It produced one early retry and one guarded
acceptance, with no fatal step; this deliberately permissive value is **not**
the recommended default.

With no retry, the new arithmetic amounts to a scalar ratio check at each
accepted Newton step. Two alternating 277-step local timing pairs were
3.11/3.39 s with retry enabled and 2.98/3.39 s with retry disabled;
the Newton and FGMRES logs were identical in each pair. These short wall
times are too noisy for a production speed claim, but show no measurable
solver-work overhead on this smooth case. A triggered retry repeats the
implicit solve and therefore costs its additional Newton and linear work.
The stress case is a controlled recovery example, not a general proof that
failures are caused by roundoff or that every recovered application
trajectory meets its error budget.

## XD publication restart A/B

These matched short windows use independent directories under
`/work/mizutaniks/wor202/adaptive_ab_20261204/runs`. The source baseline is
`53bf2ee178cc50754decdc6cc4b51e928141f2c1`; the adaptive source is
`5032b17613376591eded2178be91700ef099fd8f`. Each case compares the
baseline, adaptive source with default retry ON, and that same adaptive
binary with `nr_backward_stagnation_retry=false`. The base and ON copied
input files have identical SHA-256 hashes; the OFF file differs by that one
parameter. The input, restart and binary hashes and effective environment
are stored with each run. The comparisons start from the **same** recorded
publication restart within each case, without altering the production tree.

| Case | Slurm job / window | Nonlinear and linear work, in each of the three arms | Field, history, and timing comparison |
| --- | --- | --- | --- |
| Convection, 48 km closed-heated solar box | `355453`, `M-debug`, 56 ranks, cycles 13842–13872 | 30 ordinary strict Newton accepts, 120 Newton updates, 120 FGMRES calls, 2929 Krylov iterations; maximum final Newton L2 `3.8783e-10`, maximum cell score `2.3780e-8` versus target `5e-6`; largest recomputed FGMRES relative residual `9.9221e-9` versus target `1e-8`; zero inexact/precision-floor/roundoff accepts or backward retries | ON and OFF histories both match baseline exactly over 31 rows and 38 columns. Final double-precision `prim_full` and `uov_full` HDF5 datasets, including grid placement, are exact by `h5diff`; wall times 204.44 / 203.91 / 202.27 s (base / ON / OFF). |
| First-core AMR collapse with table EOS and MHD | `355449`, `M-test-a`, 64 ranks, cycles 2400–2430 | 30 ordinary strict Newton accepts, 90 Newton updates, 90 FGMRES calls, 897 Krylov iterations and 1794 MG preconditioner cycles in all arms; maximum final Newton L2 `1.134e-10`, maximum cell score `2.057e-7` versus target `1e-5`; largest recomputed FGMRES relative residual `1.724e-8` versus target `2e-8`; 90 bounded inexact inner accepts in each arm, zero precision-floor/roundoff accepts or backward retries | Final AMR levels, logical locations, coordinates and time match exactly. Compared with base, ON/OFF final physical HDF5 arrays differ by at most `8.883e-11` / `1.311e-10` of the corresponding base array maximum, with relative L1 at most `1.034e-14` / `1.387e-14`; no nonfinite values. Gas-mass and total-energy history maxima differ by at most `5.45e-16` / `6.32e-16` relative to their physical scale. Wall times 459.31 / 498.68 / 479.78 s (base / ON / OFF). |

This Convection window is heated and has open transport; its mass and energy
histories are compared as trajectories, not treated as closed-box invariants.
Both histories and final fields being exact shows that the new trigger logic
did not change its numerical solution in this 30-cycle interval. The timing
spread is below 1.1% and does not resolve a performance cost. The HDF5
comparison ran as XD Slurm job `355455` on `M-debug` and checked the saved
final state, not just the restart state.

The collapse HDF5 comparison ran as Slurm job `355454`. Exact equality is
too strict for these parallel AMR replays: ON and OFF also differ from each
other at similarly small scales, despite using the same binary and all 90
ordinary solves. The predeclared `1e-8` field-scale comparison criterion is
met by more than two orders of magnitude. Gas-mass and energy trajectories
agree within near-roundoff relative differences, and the saved AMR topology
is identical. This does not isolate a unique cause for the last-bit changes.
The component-wise check also passes for every physical variable: its worst
relative maximum is `1.311e-10` (`Tgas_K`, OFF). The output-only Poisson
`defect-phi` diagnostic has a `2.146e-8` relative maximum because its own
amplitude is small; its maximum absolute difference is `1.441e-11`.
The collapse FGMRES diagnostics mark 90 bounded inexact accepts in each arm,
but every *recomputed* true Schur residual is still below the explicit
`2e-8` target; this is not an outer Newton tolerance relaxation. The
first collapse wall times differed by 8.6% between base and ON, despite equal
solver work counts. After XD connectivity returned, job `355469` reversed the
order and reused the exact old binaries, input and restart. Adaptive OFF took
471.94 s and base took 448.81 s, compared with 479.78 s and 459.31 s in the
first job. Thus the OFF source was 4.46% and 5.15% slower than base in two
paired windows. This is a repeatable source-associated timing difference in
these windows; wall time alone does not identify its mechanism.
The repeated *base* final physical variables also differ from the first base
by at most `1.450e-10`, which is larger than the first base-to-adaptive OFF
maximum `1.311e-10`. The small physical field difference therefore lies
within observed same-source replay variability. The reverse-repeat JSON and
input/restart/binary hashes are saved alongside the first A/B results.

The gate-only revision removes raw-residual tracking from the ordinary
`CalculateDefect` loop and recomputes that same ordinary defect only when a
retried solve first meets strict backward-score limits. The revision patch
against `5032b1761` has SHA-256
`5413f899987200e8f586c12f994f2ab401890b93e3ddd275c20287515692178e`.
Local one-step high-radiation FGMRES and native-MG backups still pass the
independent gate with raw maxima `1.5062e-16` and `7.5885e-17`. Their final
fields match the preceding implementation exactly, as does the two-rank,
eight-block FGMRES stress result. A 277-step ordinary FGMRES run has exactly
matching history and final fields. The XD production restart and timing A/B
for this revision completed as Slurm job `355503` on `M-test-a`, 64 ranks,
using the same seed, input, environment and baseline binary. Its arm order
was revised OFF, base, revised ON. Each arm had 30 strict Newton solves,
90 Newton updates, 90 FGMRES calls, 897 Krylov iterations, 90 bounded inexact
inner flags, and zero backward retries or relaxed outer accepts. The largest
recomputed true Schur residual was `1.7231e-8` against `2e-8`.

| Job `355503` arm | Wall time | Final physical variable relative maximum vs base | Mass/energy history vs base |
| --- | ---: | ---: | --- |
| Baseline | 444.09 s | reference | reference |
| Revised retry OFF | 471.26 s | `1.802e-11` (`Tgas_K`) | gas-mass `3.801e-16`; gas internal energy `5.447e-16`; total energy `5.055e-16` |
| Revised retry ON | 472.16 s | `7.715e-11` (`Tgas_K`) | gas mass and gas internal energy exact; total energy `5.055e-16` |

The final AMR levels, logical locations, coordinates and time are exact in
both comparisons, and no HDF5 dataset contains nonfinite values. The
physical variable differences remain smaller than the `1.450e-10` maximum
observed between two baseline replays. The output-only `defect-phi` has a
relative maximum `1.894e-8` for revised ON, with an absolute maximum
`1.272e-11`. The revised OFF arm is 6.12% slower than the baseline, and
revised ON is 6.32% slower; ON is only 0.19% slower than OFF in this run.
Removing ordinary-path raw-residual tracking did not remove the timing
difference. Its mechanism remains unresolved, and this wall-time comparison
does not isolate the default trigger check from code generation or runtime
effects. The `collapse_gate_only_*` artifacts contain the full comparison,
source/input/restart/binary hashes and effective runtime settings.

For this matched A/B, Intel 2024 rejected the pinned table-MHD floor's C++
exception inside the generated `-qopenmp-simd` region. The comparison removed
that compiler flag from **both** generated Makefiles after configuration,
without changing source. The same compiler, flags and libraries were used
for both source arms. This build detail is recorded in the Slurm script and
must accompany any comparison with binaries built under other toolchains.
The source staging archive and adaptive patch SHA-256 hashes are respectively
`01d7fead97c3c654e627019ea4d192966e3bba6d14626bdcf983f7d7eab1a7a6`
and `d2969c89e17aaff9bca70f7b5e21e5787a1fdc9e76f4669d1915818fe7e74ed6`.
The per-case machine-readable comparison, input/restart/binary hashes,
effective solver environment and Slurm `h5diff` logs are in
`doc/wor202_xd_publication_restart_ab_20261204/`. Athena++ omits the history
header on these restarts because the output file number is continued; the
comparison script maps columns from the pinned problem-generator definitions
and verifies the resulting column count.

## Source decision for WOR-114

The guarded-backup feature meets the tested short-window accuracy,
conservation and convergence criteria. Subsequent `M-debug` instrumentation
localized the observed ordinary-path slowdown to the local Schur
matrix-vector work inside FGMRES; there were no extra Newton, Krylov, MG or
backup-diagnostic calls. The same instrumented operator has identical
instruction counts and mnemonic sequences in the baseline and backup
binaries, and the new input keys alone do not account for the difference.
The precise binary/runtime mechanism remains unproved. The 30-cycle
source-associated collapse difference was 4.46–6.32%; CPU-bound 4-cycle
repeats gave +2.83% for default ON and +4.56% for explicit OFF relative to
the baseline in the FLD solve phase. See
`doc/wor202_backup_performance_debug_20261204.md` for the measured phases,
job IDs, hashes and limits.

The author has expressed a preference to include the safety backup after
checking this cost. A source-only publication integration candidate is
`9c3d04b84` on independent branch
`codex/wor114-backward-backup-integration-20261204`, based on `53bf2ee`.
It includes only the four solver source files; the original WOR-114 worktree
is unchanged. The proposed default is `nr_backward_stagnation_retry=true`,
`nr_backward_stagnation_ratio=0.95`, `nr_backward_stagnation_count=2`, and
`failure_policy=abort`. Existing figure runs predate the backup and must not
be described as using it. A 30-cycle window does not establish full-trajectory
equivalence. WOR-203 interpolation changes are not part of this source patch.

## Method wording for the paper

> We solved the implicit FLD update with Athena++'s Newton–Schur formulation.
> The radiation Schur correction was computed by FGMRES right-preconditioned
> with multigrid; native multigrid was used where selected by the verification
> setup. Nonlinear convergence required both the volume-weighted L2 and
> cellwise maximum of the dimensionless gas and exchange-cancelled
> total-energy residuals to satisfy the specified Newton tolerance. FGMRES
> convergence was assessed using the recomputed Schur residual. Unresolved
> nonlinear solves aborted by default. We report any explicitly relaxed
> nonlinear acceptance or bounded inexact inner acceptance separately from
> strict convergence.

For calculations actually run with the new integration candidate, append:

> When ordinary Newton progress stalled, a one-time retry restarted the
> uncommitted implicit step using backward-error convergence scores. A retry
> was committed only after strict score convergence, a check of the ordinary
> total-energy residual against the original Newton tolerance, and positive
> finite gas and radiation energies; retry acceptance was logged separately.

For the publication calculation, report the exact per-run tolerance,
preconditioner, inexact inner cap and number of `accepted_backward_retry`
events from its effective input and log. The source defaults alone do not
establish which options an earlier publication run used. See the linked
read-only audit for the WOR-114 collapse-v2 and solar 48 km setting table.
