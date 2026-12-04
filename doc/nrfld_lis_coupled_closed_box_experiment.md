# WOR-199: coupled closed-box uniform Schur follow-up

## Setup

This follow-up uses the existing experimental `NRFLD_LIS_SERIAL` bridge on
the WOR-199 stacked Draft PR. The retained
[input](../tst/nrfld_solver_poc/athinput.wor199_coupled_closed_box) derives
from `inputs/radiation/athinput.nrfld_closed_box`: 8³ periodic cells in one
MeshBlock, two time steps, gas/radiation coupling, radiation force, and
implicit mixed-frame terms. It is a real nonsymmetric Newton–Schur problem.
All runs use one rank and one thread. Lis 2.1.26 is a static optional serial
dependency, and HDF5 output is double precision.

Build with `--prob=nrfld_advect_radiation_pulse -nrmgfld -hdf5 -h5double`,
the serial Lis include/library paths, and `--cflag=-DNRFLD_LIS_SERIAL`. The
HDF5 package here requires `--ccmd=mpicxx`; Athena `-mpi` remains off. Run
`bin/athena -i tst/nrfld_solver_poc/athinput.wor199_coupled_closed_box -d
<unique-output-directory>` and override `nrfld/linear_solver` and
`nrfld/lis_method`/`nrfld/lis_preconditioner` on the command line. Wall time
and peak RSS came from `/usr/bin/time -v`. Each solver was timed once, so
timings are functional diagnostics rather than a speed ranking.

## Results

The [CSV](../tst/nrfld_solver_poc/wor199_coupled_closed_box_results.csv)
contains each run, including its seven inner solve iteration counts. All seven
methods reached Newton convergence at both steps (4 and 3 Newton iterations).
The table gives the largest linear relative residual over those seven solves.
For Lis it is independently recomputed as `||b−Ax||₂/||b||₂` using the Schur
operator callback. Native FGMRES reports its own true residual; native MG
does not emit a corresponding linear residual or iteration count in this run.

| Solver / preconditioner | Inner iterations, total | Max linear relative residual | Final Newton L2 | Wall s | Peak RSS MiB | Result |
|---|---:|---:|---:|---:|---:|---|
| native MG | unreported | unreported | 9.65e−13 | 0.07 | 22.56 | PASS |
| native FGMRES / MG V-cycle | 31 | 8.90e−9 | 1.07e−12 | 0.08 | 22.77 | PASS |
| Lis GMRES / none | 28 | 3.95e−12 | 9.06e−13 | 0.06 | 23.42 | PASS |
| Lis FGMRES / none | 28 | 3.95e−12 | 9.06e−13 | 0.08 | 23.52 | PASS |
| Lis BiCGSTAB / none | 28 | 1.31e−15 | 9.06e−13 | 0.07 | 23.18 | PASS |
| Lis GMRES / Jacobi | 29 | 1.89e−9 | 9.06e−13 | 0.07 | 23.40 | PASS |
| Lis FGMRES / MG V-cycle | 31 | 8.90e−9 | 1.07e−12 | 0.07 | 23.36 | PASS |

Full-domain double-precision `user_out_var` arrays were compared with the
native FGMRES run. For fields with meaningful nonzero scale, the maximum
absolute difference divided by that field's maximum absolute value was
3.9e−15. Transverse velocities in the native result have magnitude around
2.5e−11; their relative differences can be order one because they are
roundoff-scale.
The largest raw field difference, 0.0625 in gas/total pressure, is about
1.3e−16 of the field maximum. The final box mass agrees to printed
precision, and box energy drift is 5.5e−15 in all runs.

## MG user preconditioner and remaining gates

The new `mg_vcycle` option registers a Lis 2.1.26 user preconditioner. Its
callback retrieves the Schur context from the USER matrix, resets the
finest/root MG levels, clears correction/source arrays, maps the Lis vector
to MG source cells, calls the existing `SolveVCycle` once by default, and
returns the correction. The exposed `fgmres_mg_vcycles` setting controls
the number of V-cycles per call. This path is limited to Lis FGMRES because
a V-cycle may vary between applications. The callback was invoked 31 times
over seven solves in the coupled case; the per-solve iteration counts match
native FGMRES+MG exactly. The maximum independently measured true Schur
relative residual was 8.90e−9. The callback result is therefore a working
serial proof of concept for this input, not a claim that the V-cycle is a
fixed linear preconditioner or that Lis FGMRES is faster than native FGMRES.

## Failed candidate

A downscaled 16³ coupled shock-tube candidate was attempted first. The
native FGMRES+MG baseline itself ended in Newton `backtracking_exhausted`
at CFL 0.03 and 0.003; it cannot isolate a Lis solver effect and is omitted
from the comparison table. This failure does not establish that the Lis
adapter is unstable on shock tubes.

Current evidence supports the small serial, one-block, uniform Schur
connection only. Multiple blocks, Lis/Athena MPI lifetime, AMR/SMR
boundaries, and larger 3D performance remain untested. The two-step case
is too short to establish a speed or memory advantage over native FGMRES+MG.
