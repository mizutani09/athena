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
`Mesh::Initialize()` currently starts the main hydro/scalar/FLD receives plus
the Newton-state receives for every local MeshBlock, starts all corresponding
sends, and only then waits and clears them block by block.  At about 3,872
MeshBlocks this leaves roughly thousands of persistent operations active per
rank.  The observed location (the third variable in the wait order) and the
one-node/multi-node difference make MPI progress or communication-resource
pressure the leading hypothesis.

## Next discriminating gate

Job 353396 is the three-M-node baseline with tracing restricted to the AMR
reinitialization.  It also records whether an old FLD request is incomplete
before request replacement.  If it reproduces with matching tags and complete
old requests, the next A/B test will serialize the initialization exchange by
boundary variable: start, send, receive, and clear one variable over all local
MeshBlocks before starting the next.  This keeps the physical update unchanged
while bounding the number of simultaneously active MPI operations.
