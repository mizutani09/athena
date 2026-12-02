# WOR-182 FLD AMR MPI hang audit

## Failure signature

The long rotating and non-rotating continuation jobs 352775 and 352774 did not
advance for most of their 12-hour allocations.  Their last complete states were
respectively `t=1991.991` and `t=981.685`.  This was not an FGMRES convergence
failure: the last rotating implicit solve converged in seven Newton iterations
to `L2=6.92e-12` and `Linf=9.28e-9`.

Job 353364 reproduced the rotating failure with 168 MPI ranks on three M nodes.
The next Newton defect collective was reached by 136 ranks, while 32 ranks did
not enter it.  Attaching GDB to one lagging rank placed it in
`BoundaryVariable::ReceiveAndSetBoundariesWithWait()` during
`Mesh::Initialize(2)`.  Disassembly identified the wait as the third main-state
exchange, `FLD::u_rad_fldbvar`, after hydro and passive scalars had completed.

## Checks completed

- Job 353394 ran the same restart with 168 MPI ranks on one 512-GB P node.  It
  completed two cycles and crossed the same AMR rebuild.
- Its trace contained 84,146 FLD persistent send and receive setup records.
  The multisets matched exactly in source rank, destination rank, MPI tag, and
  message size; no neighbor/tag construction mismatch was found.
- Job 353397 repeated one cycle while inspecting pre-existing FLD persistent
  requests during AMR reinitialization.  All 3,978 reused send/receive requests
  reported complete; no active old request was observed on the one-node path.
- Both one-node jobs produced valid final restart files.  Slurm reported a
  1.32-GB `MaxRSS` for the job step and about 328 MB for the batch process in
  job 353397.  The earlier one-M-node attempt failed only
  because the full mesh exceeded that node's 110-GB allocation.

## Current interpretation

The failure depends on the multi-node communication path and is not explained
by the EOS, the nonlinear solve, FGMRES, or a deterministic MPI-tag mismatch.
The baseline `Mesh::Initialize()` starts the main hydro/scalar/FLD receives plus
the Newton-state receives for every local MeshBlock, starts all corresponding
sends, and only then waits and clears them block by block.  At about 3,872
MeshBlocks this leaves roughly thousands of persistent operations active per
rank.  The observed location (the third variable in the wait order) and the
one-node/multi-node difference make MPI progress or communication-resource
pressure the leading hypothesis.

## Bounded-exchange A/B

Three-node job 353396 repeated the AMR-only trace.  It constructed 55,182 FLD
send/receive pairs and found all 3,736 reused send and receive requests complete
before replacement.  Two ranks were ultimately waiting for sends from rank 76,
whose trace stopped before the final 72 FLD sends.  The trace itself produced
50 MB of rank-interleaved standard output, however, so this run cannot
distinguish an MPI-progress stop from launcher-output backpressure.  It was
cancelled rather than left to consume its full allocation.  The earlier
low-output job 353364 remains the clean evidence that the production ordering
can stop in the FLD receive.

Commit `ef33d7a61` changes only the initialization communication schedule.  It
completes start, send, receive, and clear for one boundary variable over all
local MeshBlocks before starting the next variable.  The physical update,
neighbor graph, tags, buffer packing, and AMR interpolation are unchanged.
This bounds the number of simultaneously live MPI operations and aligns all
ranks on the same physical variable.

One-node P-debug job 353406 passed this path in 33.27 s, including the AMR
rebuild, the post-AMR zero-dt solve, and final restart output.  The
discriminating three-node, 168-rank, no-trace job 353408 also passed the same
path in 90.99 s.  It converged the post-AMR Newton solve in seven iterations
(final normalized L2 defect 6.92e-12, maximum defect 9.28e-9), wrote the final
restart, and exited normally.  This differs from the stalled baseline only in
the bounded initialization schedule and therefore supports excessive
simultaneously live persistent operations as the critical cause.

Rotating multi-cycle gate 353409 completed seven consecutive AMR rebuilds on
three nodes, with every nonlinear solve converging in five or six iterations.
It reached `t=1994`, wrote a valid 3.85-GB restart, and exited normally in
239.20 s.  The original non-rotating gate 353410 stopped before numerical work
because its restart retained an active core-relaxation radius while the launch
overrode only the global damping time.  The launcher now always forwards the
negative disabled-radius sentinel, so restart-persisted relaxation cannot be
accidentally reactivated.

Commit `26609624e` applies the same bounded schedule to the second ghost
exchange performed after the 4wz midpoint correction.  Without this change,
the fourth-order initialization path could recreate the all-variables-live
pattern after the first exchange had bounded it.  The clean production binary
contains both schedule changes and has all FLD request tracing removed.
One-node non-rotating production gate 353432 passed both initialization
exchanges and two nonlinear steps, reached `t=950.25`, wrote a 2.2-GB restart,
and exited normally in 83.45 s.  Three-node non-rotating and rotating production
gates 353434 and 353437 are queued before resuming multi-dynamical-time runs.

Diagnostic FLD request tracing has been reverted from the production branch;
the opt-in Newton collective trace remains available for future localization
without normal-run output or communication overhead.
