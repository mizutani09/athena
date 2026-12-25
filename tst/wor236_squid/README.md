# WOR-236: SQUID FLD cost decomposition

This directory is isolated from the publication source and production defaults.
The parent worktree is pinned to commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`
and `src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`.
The copied weak input has SHA-256
`36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`.

## Conditions

SQUID CPU: one node, 64 MPI ranks, one 64^3-cell MeshBlock per rank,
256^3 global cells, `OMP_NUM_THREADS=1`, `I_MPI_PIN_DOMAIN=core`,
`BaseCPU/2025` and `hdf5/1.12.3.mpi` modules.
The original pinned binaries were copied from WOR-229. The FLD binary SHA-256 is
`fc1a91daf9c51b7870030a79f62fd6e2dbf50a0cb5df558a654aa7a404bd7121`.
Every run retains its binary and input hash, nodefile, stdout/stderr, status,
rank timer JSON, history, and HDF5 output if completed.

`prepare_inputs.py` generates all case and time-step inputs. Cases A–G
isolate linear tolerance, preconditioner, Krylov method, and radiation force.
`C_newton1`, `E_newton1`, `F_newton1` are one-correction diagnostics; they are
not declared converged without the Newton residual check. The time-step sweep
also compares both solvers at 1e-4 and 1e-8 linear tolerance.

Run sequence: `pilot.pbs` (A/E at 1 and 64 ranks, 4 cycles), `screen.pbs`
(remaining cases and one-correction diagnostics, 4 cycles), `dt_screen.pbs`
(five time steps and four solver configurations, 4 cycles), then
`main_abcg.pbs` (A/B/C/G, two runs each in alternating order,
1 warm-up + 90 timed steps). Screening failures are retained as failures;
they are never used as fast timings.

`dt_low.pbs` is a separate diagnostic at dt=1e-11, 1e-10 and 1e-9,
adding FGMRES+Jacobi to distinguish Krylov and preconditioner effects.
`dt_crossover.pbs` repeats the converged MG/Jacobi pair at these three dt
values in three independent one-node allocations, twice per condition
per allocation in reversed order, with 1 warm-up + 30 timed steps and no
HDF5 output. It remains separate from the 90-step A/B/C/G series.
`paired_rss.pbs` remeasures MHD-only with A/B/C/G in one allocation and
records `/usr/bin/time` peak RSS for every MPI rank. Its first/last
MHD and A runs permit same-allocation ratios.
At the reference density, the input units imply code light speed
9.48027e5 and Rosseland extinction 0.0149598. Taking the diffusion-limit
coefficient c/(3 sigma) and dx=4/256 gives nominal diffusion numbers
0.865, 8.65, 86.5, 865 and 8.65e6 for dt=1e-11, 1e-10, 1e-9,
1e-8 and 1e-4 respectively. The actual flux limiter and density vary
spatially, so these are reference estimates, not measured eigenvalues.
`initial_diffusion.py` reconstructs the analytic PGen initial field and
the source face gradient, opacity and limiter formulas. At dt=1e-8 it
finds face D dt/dx^2 min/median/max = 50.47/80.27/863.24; the difference
from the lambda=1/3 reference reflects flux-limiter variation. These are
initial-state reconstructions, not coefficients captured after the first
explicit stage.

Run `python3 tst/wor236_squid/aggregate.py REMOTE_ROOT --output summary.csv --jobs-output jobs.csv`
to regenerate per-run timing, solver and conservation summaries. The
`compare_fields.py` script compares final HDF5 fields at matching mesh and
physical time using relative L2 and maximum absolute differences.
`plot_results.py summary.csv PREFIX` generates completed-run time and phase
charts with median/IQR; failures remain visible in the CSV and are never
shown as speed points.
`summarize_results.py summary.csv PREFIX` regenerates condition medians,
time-step medians and within-allocation ratios.

The literal `nr_niteration=1` diagnostic fails during a zero-dt
initialization solve: fixed-count mode tries to correct an already-zero
defect and exhausts backtracking. `newtoncap_screen.pbs` retains the normal
threshold and caps corrections at one. The subsequent zero-dt equilibration
requires more than one correction, so this run reports its accepted trial's
nonlinear residual and correctly aborts at the cap before any physical step.
Neither run is counted as converged timing.

## Initial findings, 2026-12-25

Pilot job `1957410.sqd`: A completed at 1 and 64 ranks. E completed at
1 rank but failed on 64 ranks with 200 BiCGSTAB iterations and true relative
residual 7.788 (target 1e-4) during its second linear solve. Screening job
`1957411.sqd`: B/C/G completed the short run; D/F hit the 200-iteration
limit. The one-Newton-correction cases completed four cycles, but final
accuracy remains to be checked. Time-step screen job `1957415.sqd` and
91-step paired job `1957416.sqd` were submitted; results are pending.

The 1e-8 time-step BiCGSTAB+Jacobi run also failed at 200 iterations with
true relative residual 2.94e-3. This is an observed failure for the fixed
weak-scaling coupled problem, not evidence that Jacobi is generally ineffective.

## Archived results

`results/raw_logs.tar.gz` is the full text-log/timer/RSS archive for 12
one-node jobs (SHA-256
`40a0e3d60531b37f9e2c5ef2e3ed550db2064d9b1200560ac0aaa01af6e77787`).
It contains 64 rank timers per completed 64-rank run. The large HDF5 fields
remain at `/sqfs/work/K2513/u6c645/wor236_20261225/`; the six final-field
comparison JSON files are under `results/`. No HDF5 data are needed to
regenerate timing, solver, conservation, RSS and job accounting tables:

```sh
mkdir -p /tmp/wor236_raw
tar -xzf tst/wor236_squid/results/raw_logs.tar.gz -C /tmp/wor236_raw
python3 tst/wor236_squid/aggregate.py /tmp/wor236_raw \
  --output tst/wor236_squid/results/run_summary.csv \
  --jobs-output tst/wor236_squid/results/jobs.csv
python3 tst/wor236_squid/summarize_results.py \
  tst/wor236_squid/results/run_summary.csv tst/wor236_squid/results/summary
python3 tst/wor236_squid/plot_results.py \
  tst/wor236_squid/results/run_summary.csv tst/wor236_squid/results/wor236
```

The individual PBS receipts, nodefiles, module lists, input/binary hashes,
stdout/stderr and all valid slow trials are preserved in the archive.

## FLD solve internal timing addendum

The independent benchmark-only source branch
`codex/wor236-squid-profile-20261225` (`e0583e185`) adds rank-local nested
timers to the fixed solver, without changing its numerical operations.
Build job `1958186.sqd` and measurement job `1958234.sqd` are archived in
`results/profile_archive.tar.gz`. The measured binary SHA-256 is
`b52f3371c4488c609b5ebb50c817657cc75439ceef5959a46620dd6b1745875e`.
Both original and instrumented binaries ran in one allocation in the order
original/profile/profile/original, first for 4 and then 30 timed steps after
one warm-up. The 31-solve iteration and true-residual sequences and all timed
Newton diagnostics are identical in the full runs.

```sh
mkdir -p /tmp/wor236_profile
tar -xzf tst/wor236_squid/results/profile_archive.tar.gz -C /tmp/wor236_profile
python3 tst/wor236_squid/summarize_profile.py /tmp/wor236_profile \
  --output-dir tst/wor236_squid/results
python3 tst/wor236_squid/build_cost_report.py
```

The self-contained discussion handoff is `results/cost_breakdown.html`.
The rank-0 `fld_solve` internal categories are mutually exclusive; MG and
Schur matvec include their own MPI calls and waits. Direct FGMRES
`MPI_Allreduce` is timed separately but does not represent all MPI costs.
See `REPORT.md` for the measurements and limits.

Flock et al. (2013), A&A 560 A43, reports a different FLD method: a
linearized temperature update, Jacobi-preconditioned BiCGSTAB, relative
L2 threshold 1e-4, and radiation force omitted from the momentum update in
their disk application. Their 22.5% radiation-module fraction is an
in-application phase breakdown and should not be used as a direct speed
prediction for this coupled weak-scaling problem.
See https://files01.core.ac.uk/download/pdf/52677532.pdf .
