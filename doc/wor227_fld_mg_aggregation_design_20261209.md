# WOR-227: CPU rank aggregation design for NR-FLD MG

## 3-D cubic follow-up

The primary geometry is now the coupled 3-D HD+FLD case documented in
`wor227_3d_cubic_layout_20261209.md`. The user-requested 64³ cells/block ×
4³ blocks on 64 ranks passed 12 cycles with a strict 1e-8 linear target
after choosing a convergent `dt=1e-5`. It has one block per rank and one
static remote boundary edge per peer: rank-pair aggregation has no block
messages to combine in this baseline. A matched 32³ × 8³ layout (8 blocks
per rank) was 27.7% slower in FLD solve time in one same-node
A1/B1/B2/A2 comparison with no other jobs in the before/after snapshots,
despite identical FGMRES iteration counts. It
offers up to 5.85 static edges per peer on average, but this is only a
topological upper bound. Mach 2/5 shock results below remain numerical
cross-checks, not the sole performance geometry.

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

## Mach 2/5 MG-only diagnostic (XD job 360303)

The isolated diagnostic source is `codex/wor227-fld-mg-diagnostic-20261209`
at `74b31017fb3fb7e2d39a3758657500ecc586c83b` (`src/` tree
`cb658bea14f16156309f7e16e0741e564d29d366`). Only
`src/bvals/cc/mg/bvals_mg.cpp` has counters; the pinned source and timing
binaries remain unchanged. Job `360303` built it on `M-test-a` with Intel
2024.0, Intel MPI 2021.13, parallel HDF5 1.14.5 and `-O3`. Binary SHA-256:
`3bb7965a79a254aaa0bcf569fd6801ab57d2afb3422c0104a909af91cf96d1ca`.
Both cases ran 4 cycles on 8 ranks with the standard native FGMRES+MG path.
Their input SHA-256 values are in the audit. The diagnostic histories were
byte-identical to the corresponding fixed-source 4-cycle runs in jobs
`360262`/`360263`, as were all `[LINEAR_FGMRES]` records. This validates the
short diagnostic's behavior; it is not a performance measurement.

| Four-cycle case | Median MG Isends per rank | Median MG sent bytes | Mean bytes per MG send from medians | Median MG fraction of all Isends | Median MG fraction of all Iprobes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mach 2 | 41,184 | 977,152 | 23.7 | 100% | 90.2% |
| Mach 5 | 25,362 | 614,656 | 24.2 | 100% | 91.1% |

The Isend/Irecv and sent-byte fractions are 100% on every rank in these
short runs. The coefficient exchange contributes 1,008 of 288,288 total MG
Isends in Mach 2, and 1,134 of 177,534 in Mach 5; the remaining messages
are MG solution boundaries at local MG levels 1 and 2. The per-rank probe
share ranges from 89.2 to 91.2% (Mach 2) and 61.3 to 98.9% (Mach 5).
These call counts do not show that MPI dominates wall time.

The published Mach 2/5 inputs have one MeshBlock across x2 and x3 and 4
cells per MeshBlock in x1: 128 blocks total for Mach 2, 1024 for Mach 5.
With eight ranks, remote neighbors are confined to rank partition seams.
The diagnostic counts support this pattern: ranks 0 and 7 post exactly half
as many MG Isends as each interior rank (20,592 versus 41,184 for Mach 2;
12,681 versus 25,362 for Mach 5).
Thus a peer-rank aggregate has little opportunity to combine messages from
many different blocks within one MG exchange epoch in these shock tests.
This is a topology-based inference, not a measured aggregation factor.
**Do not build or adopt the H16/H73 rank-aggregation prototype on the basis
of Mach 2/5 counts alone.** A CPU profile and an exchange-epoch peer-fanout
measurement would be needed before investing in that transport change for a
multidimensional FLD workload. The current scientific target remains FLD
efficiency, and gravity MG is not an adoption benchmark.

The raw receipt is outside the repository at
`/home/kosuke/simulation/athena-wor227-results-20261209/fld_mg_diagnostic_360303/`;
derived per-rank and per-level JSON is in `doc/wor227_cpu_results_20261209/`.

## Fixed-source CPU profile (XD jobs 360317 and 360324)

The fixed source `54494e9ee` was separately compiled with `-O3 -pg` on
`M-debug` (build job `360317`; binary SHA-256
`fb523dab0d13cdf5c807b4bbd4fa61a2bebf2ff1e089f167ff01c183a2806741`).
Its first short Mach 2 profile completed, but the following Mach 5 run
failed opening its shared input path; job `360317` is marked failed. The
same binary was then reused in job `360324` with an input copy in each
rank's independent working directory. Both runs completed: Mach 2 for 200
cycles, Mach 5 for 30 cycles, 8 ranks, standard native FGMRES+MG.
Compared with fixed-source non-profiled jobs `360259`/`360260`, Mach 2
retained 400 FGMRES calls/5,210 iterations and Mach 5 retained 87 calls/691
iterations; all Newton solves converged. The history columns for time,
density, x1 momentum, total energy and radiation diagnostics match at their
printed precision. Only near-zero transverse momentum and kinetic-energy
columns differ slightly with the instrumented build.

| `gprof` flat self time, median of 8 ranks | Mach 2 | Mach 5 |
| --- | ---: | ---: |
| `linearMG::Smooth` | 20.8% | 38.0% |
| MG boundary send | 15.9% | 9.7% |
| MG same-level unpack | 13.3% | 6.7% |
| MG receive function | 2.2% | 1.3% |
| MG periodic x3 inner boundary | 1.5% | 6.2% |
| Schur local matrix application | 2.8% | 2.4% |

The profile is a **candidate locator**, not a production time breakdown.
`-pg` instruments calls and can inflate frequently called functions; it
samples CPU time in the executable, not MPI wait or FLD wall time. It shows
that rank aggregation is a poor first implementation target for these thin
shocks, while MG smoothing and per-block boundary work merit inspection.
The next safe experiment is a small CPU-only, opt-in change to repeated
per-block MG boundary bookkeeping, with mesh-rebuild invalidation and
Mach 2/5 fixed-binary A/B gates. No profile result itself is an adopted
optimization. Raw gprof text and manifests are outside the repository at
`/home/kosuke/simulation/athena-wor227-results-20261209/fld_gprof_360324/`;
the eight-rank summaries are in `doc/wor227_cpu_results_20261209/`.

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
