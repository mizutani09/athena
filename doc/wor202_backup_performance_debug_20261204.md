# WOR-202 / WOR-114: XD diagnosis of guarded-backup timing

## Decision and scope

The guarded retry is useful in the demonstrated radiation-dominated failure
and preserves the tested short-window accuracy and conservation checks. This
investigation localizes the observed collapse slowdown to the ordinary
FGMRES Schur matrix-vector calculation, even when no retry is triggered. It
does **not** establish a unique hardware or compiler cause. There are no
extra Newton, Krylov, MG, or backup-diagnostic calls in the matched production
windows. The author requested a publication candidate containing the backup;
the source-only integration commit is `9c3d04b84` on
`codex/wor114-backward-backup-integration-20261204`, based on `53bf2ee`.
The former WOR-114 worktree remains unchanged. The measured short-window
cost, roughly 3–6% in the collapse examples, must be included in the source
decision. WOR-203 changes are excluded.

## Reproduction and provenance

All XD jobs used one reused SSH ControlMaster, Slurm `M-debug`, and independent
directories under
`/work/mizutaniks/wor202/adaptive_ab_20261204/runs`. The 64-rank AMR
table-EOS MHD collapse replay starts from the same cycle-2400 publication
restart. The baseline source is `53bf2ee178cc50754decdc6cc4b51e928141f2c1`;
the optimized guarded source is `e5440f5ac` plus documentation commit
`50d067c8b`. Both were compiled with Intel 2024, `-O3 -ipo -xhost` on
independent copied trees. The matched input experiment made the base and
default-ON `input.used` files byte-identical. Raw input, restart, executable,
and effective-environment hashes are in
`doc/wor202_xd_performance_debug_20261204/`. Source patch, jobs, and build
hashes are recorded there; raw timing files and full solver logs remain in
the independent XD run directories.

One preparation job (`355537`) stopped before the solve because its input
lacked a `<performance>` section. Job `355538` completed all three physical
replays and wrote every rank timer, but its final Slurm status is FAILED
because the wrapper checked the timer one directory too high. The wrapper
was fixed before later jobs. Build job `355550` stopped before compilation
because the cluster has Python 3.6; the patcher was corrected. Job `355572`
was canceled after ten seconds to avoid overwriting the earlier diagnostic
binaries; their SHA-256 hashes were verified unchanged. These preparation
attempts are excluded from the timing comparisons.

## Timing results

The earlier 30-cycle `M-test-a` collapse replay, job `355503`, took 444.09 s
(base), 471.26 s (guarded source with retry OFF), and 472.16 s (retry ON).
All arms had 30 strict Newton accepts, 90 FGMRES calls, 897 Krylov
iterations, and zero backup triggers. Its source-associated wall-time
difference is 6.12–6.32%; default ON versus OFF is 0.19% in that run.

The existing `PerformanceTimer` was enabled with `warmup=0` on XD `M-debug`.
Its per-rank `fld_solve` interval excludes startup and final snapshot output.
The first 8-cycle replay (`355538`, uninstrumented binaries) gave rank-mean
FLD solve times of 109.36 / 114.15 / 114.01 s (base / OFF / ON). The
explicit integrator, gravity, opacity preparation, AMR, and in-loop output
phases did not show a corresponding increase. Thus the difference is inside
the implicit solve, not caused by final HDF5 output.

An identical temporary timing patch was then applied to both source copies;
the resulting `355554` run gave 8-cycle FLD solve times of 110.41 / 115.21 /
111.28 s. The 24 linear solves spent 93.54 / 96.98 / 93.73 s in total; the
FGMRES solver portion was 88.96 / 92.44 / 90.09 s. The changing ON/OFF gap
across short runs shows that wall time alone is noisy even on the same node.

The balanced, CPU-bound `M-debug` job `355566` used the sequence base–OFF–ON–
ON–OFF–base, four identical cycles per arm, `--cpu-bind=cores`, and the
uninstrumented binaries. Rank-mean FLD solve times were:

| Arm | First 4 cycles | Second 4 cycles | Pair mean | Change from base mean |
| --- | ---: | ---: | ---: | ---: |
| Base | 56.266 s | 55.528 s | 55.897 s | reference |
| Retry OFF | 57.290 s | 59.603 s | 58.446 s | +4.56% |
| Retry ON | 57.243 s | 57.711 s | 57.477 s | +2.83% |

The 4-cycle instrumented job `355740` found similar MG-preconditioner time
for all arms: 27.918 / 28.355 / 27.878 s. Its Schur operator time was
15.593 / 17.849 / 18.012 s. The further instrumented job `355745` split
that operator: face-moment synchronization took 2.329 / 2.361 / 2.369 s,
whereas the remaining local matrix-vector work took 11.967 / 16.240 /
16.482 s. The slowdown is in that local operator work, not in extra MG
cycles, halo exchanges, or global reductions. The profiled runs each had
12 FGMRES calls and 11 ten-iteration calls plus one nine-iteration call.

The matched-input job `355751` pre-populated all new retry keys in **all**
arms. Base and default-ON inputs have the same SHA-256 hash. Its rank-mean
4-cycle FLD times were 54.581 / 56.565 / 58.144 s. The input-key allocation
pattern alone does not explain the source-associated timing difference.

Inspection of the two Intel `-ipo` binaries from job `355745` found equal
instruction counts and mnemonic sequences for the FGMRES operator lambda
(2598 instructions) and `NRFLD::CenteredInterfaceFaceTerm` (148
instructions). Their machine-code sizes are respectively 13,320 and 809
bytes in both binaries; 217 and 6 bytes differ, consistent with changed
addresses/relative operands. The comparison shows no added operator
instructions in those binaries. It does not prove that code
placement, data alignment, cache behavior, or another runtime effect is the
cause. No optimizer-level conclusion is claimed from these short tests.

## Publication use

The proposed default remains `nr_backward_stagnation_retry=true`, ratio
`0.95`, count `2`, with `failure_policy=abort`. It activates only after the
specified stalled/gas-dominated ordinary solve and accepts only after strict
backward-score convergence, the ordinary total-energy residual gate, and
positive finite energies. In the collapse and Convection production restart
windows it never activated; the publication calculation that produced the
existing figures predates this feature and must not be described as using it.
The new source can be selected as a publication candidate, with this measured
runtime range and the 30-cycle accuracy/conservation evidence attached.
Full-trajectory equivalence and a universal runtime bound are not inferred.
