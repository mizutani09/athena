# Frozen-source efficiency audit

This is an interpretation of the measured, unchanged final build. It is not
an optimization result and introduces no solver or default change. The
controlled ideal-gas A/B diagnosis in `COST_RATIO_DIAGNOSIS.md` supersedes
the earlier assumption that this workload's MG iteration cost was the first
optimization target.

The principal measured regression is repeated evaluation of
`NRFLDPrototype::CenteredFaceTrial()` in cell/face loops. Its legacy-mode
result is false, but each call traverses `SharedCoeff()`, `Enabled()` and
`getenv`. The same-input old/final comparison gives 0.253 versus 1.535
s/step in the implicit phase with identical 106 timed FGMRES iterations.
A diagnostic build that fixes this already-false predicate reduced the
instrumented final implicit phase from about 1.55 to 0.35 s/step and the
Schur matvec from 5.476 to 0.422 s over the full run. MG V-cycle time
changed little. This benchmark must not use the diagnostic binary; a safe
general implementation would evaluate the runtime mode outside inner loops
while preserving its replay/override semantics, then pass numerical and
performance checks across legacy and prototype AMR cases.

The current periodic MHD+FLD workload spends a median 84.3% of the 1- and
5-node measured windows in `fld_solve`. Every measured step needs one
Newton update; the 30-step windows require 300 FGMRES iterations at 1/5 nodes,
286 at 10 nodes and 271 at 20 nodes, with one MG V-cycle configured per
Krylov iteration.
Backup and special linear-acceptance flags are all zero.
The 1→5-node efficiency of 96.6% implies only about 0.110 s/step of
additional wall time at five nodes, far less than the 3.225 s total. A
change targeting this particular scaling loss alone has limited near-term
absolute benefit; removing the repeated flag evaluation would matter more
for this legacy-mode workload. The 20-node raw wall-time efficiency is
97.0%, but the iteration count also falls, so this value is not pure
communication efficiency.
The rank-phase summary in `phase_spread.json` gives median-rank `fld_solve`
times of 2.625 and 2.720 s/step at 1 and 5 nodes. Thus about 0.095 s of
the roughly 0.110 s/step observed increase is recorded inside the aggregate
implicit phase. These phase timers include synchronization and rank arrival
waits; they do not isolate arithmetic, MPI traffic or coarse-grid work.

The final build logs warn that the global coarsest MG grid has 560 degrees
of freedom at five nodes and is solved iteratively, not exactly. With the
fixed one-block-per-rank mapping, this coarse grid grows with node count.
Its contribution to `fld_solve` is **not** separately timed here, so the
warning identifies a profiling target rather than a demonstrated cause of
the observed scaling trend. A later study could time MG levels, rank waiting,
boundary progress and coarse solves before considering rank agglomeration or
communication changes.

Earlier WOR-183 profiles on different application states found MG V-cycles
and task polling prominent in convection, and the centered-face FGMRES
matvec prominent in collapse. The simple removal or throttling of MPI
`Iprobe` regressed the tested convection cases, so it is not an obvious
ready-to-enable improvement. A separate face-matvec candidate improved a
collapse trial, but it was built against a different frozen source and
requires a new source-specific numerical and field comparison before use.
Neither legacy candidate is enabled in the present measurements.

The benchmark's initial HDF5 snapshot is large (about 73 GiB for all nine
five-node runs), even though it lies outside the timed window. If this
campaign is repeated, suppressing that initial snapshot in *all* conditions
would reduce storage and turnaround without changing the measured physics.
The current published timing runs retain an identical output configuration
at every node size.
