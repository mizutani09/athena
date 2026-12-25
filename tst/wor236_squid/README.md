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

Flock et al. (2013), A&A 560 A43, reports a different FLD method: a
linearized temperature update, Jacobi-preconditioned BiCGSTAB, relative
L2 threshold 1e-4, and radiation force omitted from the momentum update in
their disk application. Their 22.5% radiation-module fraction is an
in-application phase breakdown and should not be used as a direct speed
prediction for this coupled weak-scaling problem.
See https://files01.core.ac.uk/download/pdf/52677532.pdf .
