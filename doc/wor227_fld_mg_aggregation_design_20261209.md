# WOR-227: CPU rank aggregation design for NR-FLD MG

## Decision from the first FLD trials

NR-FLD Mach 2/5 A/B tests used the pinned source `54494e9ee` and two separate
MG receive-progress trials. Both trials preserved the tested histories,
Newton/FGMRES counts, and end-cycle stored shock fields. Neither is selected:
removing `MPI_Iprobe` entirely made `MPI_Test` polling grow sharply in Mach 5;
one probe per receive pass also increased polling. Timings on the shared XD
M-debug node changed as other jobs entered or exited. The detailed jobs,
hashes and counters are in `wor227_h92_cpu_reference_audit_20261209.md`.

The next candidate should address the many small messages rather than only
the progress call. PMPI counted about 25,000 Isends per rank over four Mach 5
cycles, with about 24 bytes per Isend on average. These are *all-process*
counts, so the MG fraction must be measured before implementing aggregation.
The H92 OpenACC H16/H73 design is a reference; its fused GPU path does not
exist in the CPU task-list.

## Baseline communication path

- `src/bvals/cc/mg/bvals_mg.cpp`: `StartReceivingMultigrid` posts one Irecv
  per remote neighbor; `SendMultigridBoundaryBuffers` packs and Isends one
  buffer per remote neighbor; `ReceiveMultigridBoundaryBuffers` probes and
  tests each pending request. `ClearBoundaryMultigrid` retires requests.
- `src/task_list/mg_task_list.cpp`: per-block receive, send, receive and clear
  tasks determine when data may be consumed. A rank-level exchange must
  preserve these task dependencies and progress while other blocks execute.
- `src/multigrid/multigrid_driver.cpp`: constructs the MG task lists and also
  exchanges coefficients before solves. Face-only and FAS modes use different
  buffer sizes and boundary selections.
- `src/bvals/bvals_interfaces.hpp`: `BoundaryData` stores up to 56 per-neighbor
  requests and status flags. Existing code reuses buffers and can rotate
  three colors; aggregation must not reuse a live staging buffer.

## Proposed CPU-only staged prototype

1. Instrument `MGBoundaryValues` sends, receives and polling in a diagnostic
   build. Count calls and payload bytes for NR-FLD MG separately from hydro,
   flux correction and other MPI traffic. Report counts by Mach case and
   refinement level. Do not put diagnostics in timing binaries.
2. Introduce an opt-in rank exchange owned by the MG driver for one well
   defined exchange epoch: level, boundary quantity, color and FAS/face-only
   choice. Gather each block's remote neighbor payload into a rank-pair
   staging buffer. Keep the existing per-neighbor path as the default and
   fallback while the prototype is validated.
3. Give each staged entry an explicit destination block and buffer ID, size
   and offset. Exchange or derive matching descriptors before posting the
   aggregate receive. Avoid relying on iteration order of neighbor arrays
   across ranks. Use a dedicated phase tag/communicator so concurrent MG
   exchanges cannot cross-match.
4. Post one Irecv and one Isend per peer rank for that epoch. After a peer
   receive completes, scatter its entries into the existing block receive
   buffers and change only those entries' status to `arrived`. The block
   receive tasks may then unpack as before. Do not block waiting for all
   ranks; maintain nonblocking progress and task-list ordering.
5. Invalidate descriptor and staging caches on mesh repartition, AMR regrid,
   MG hierarchy rebuild and capacity growth. Track allocation generation,
   not raw pointer identity; the donor H95 correction shows that a resized
   staging buffer can invalidate cached addresses.

## Gates before adoption

The implementation branch should be separate from the FLD paper source and
from the rejected probe trials. At each gate record source/input/binary hashes,
MPI and compiler versions, effective parameters and Slurm job IDs.

1. Serial and 2-rank uniform Mach 2/5 smoke tests: finite fields, strict
   Newton convergence, identical FGMRES/MG iterations and true residuals,
   history and end-cycle HDF5 fields versus fixed source.
2. 8-rank uniform Mach 2/5, then supported AMR/regrid/restart cases: check
   conservation, fields, boundary completion, and no stale requests after a
   mesh change. Exercise periodic and user x1 shock boundaries, face-only
   and coefficient exchanges where used.
3. Count MG-only Isends/Irecvs, bytes, probes and tests again. Aggregation
   should materially lower message count without increasing global waits or
   losing overlap. Record per-rank spread, not only a mean.
4. Alternate fixed and prototype binaries on the same CPU allocation, with
   enough cycles for stable FLD solve timing. XD currently ignores
   `--exclusive` for one-node jobs; any shared-node run must log co-scheduled
   jobs and is descriptive if contention changes during A/B. Judge total
   NR-FLD wall time and solve time, not gravity MG alone.

No donor source is needed for this prototype. The only adopted code, if the
gates pass, should be an independently written CPU implementation with a
documented fallback and a clear supported configuration.
