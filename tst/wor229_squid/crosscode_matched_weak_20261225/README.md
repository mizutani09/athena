# SQUID matched HD+FLD weak scaling (comparison-only)

WOR-229 follow-up, 2026-12-25. This series is separate from the paper's
adopted Athena++ measurements and the earlier oblique-wave cross-code pilots.
The XD input-tuning campaign WOR-235 was canceled; its settings are useful
background, not measurements in this series.

## Specification

- Athena++ fixed source `54494e9ee31c8abf87e2a7b9429748516383dd5d`,
  source tree `62db17d416cd7f2e733b134d95f939a7c33746cf`.
- Periodic 3D LTE benchmark from `nrfld_lis_performance_ideal.cpp`: code-unit
  density `1000(1+0.05 S)`, pressure `600(1+0.02 S)`, velocity zero,
  radiation energy `a_r (p/rho)^4`, and
  `S = sin(2πx) sin(2πy) sin(2πz)`. Gas gamma 5/3, mu 2.381,
  physical rho/energy/length units `1e-18 g cm^-3`, `1e-9 erg cm^-3`,
  `1.495978707e13 cm`, and Planck/Rosseland opacity `1 cm^2 g^-1`.
- Each rank has `64^3` active cells; SQUID uses 64 MPI ranks per node, one
  thread per rank, CPU core binding. Domain lengths are integer multiples of
  the unit box, giving the same `1/64` cell width at all node counts.
- Athena++, MPI-AMRVAC, and CASTRO have 1/2/4/8/16/32/64-node inputs.
  RAMSES's current uniform cubic-root input has 1/8/64-node inputs only;
  missing points must remain gaps. Do not interpolate them as measurements.
- Athena++ uses the existing publication binary and fixed `dt=1e-4` code
  units. MPI-AMRVAC and CASTRO use the corresponding fixed physical time
  step. RAMSES has no fixed-step input in this branch; a CFL factor of
  `0.0195` is calibrated from the 1-node short pilot to produce about
  `1e-4` code-unit steps. Its actual final time must pass a 2% gate.
- One warm-up plus 90 timed steps is the intended long-run window. Per-code
  timers are native to each program; their definitions are recorded in
  `aggregate_long.py`. Separate weak-efficiency curves are defensible once
  validated, while absolute seconds per step require the timer-definition
  caveat and matched-accuracy review.

The naturally selected spatial layouts are Athena++ `64^3` MeshBlock,
MPI-AMRVAC `32^3` blocks (the prior `64^3` test was 2.3 times slower),
CASTRO `64^3` grids with its source-default `init_shrink=1` and
`sum_interval=-1`, and RAMSES fixed cubic root mesh. Solver algorithms and
their tolerances are native to each code and are recorded in the inputs.
The comparison-only initializers and CASTRO neutral species with mu 2.381
are in `generated/overlay`. The original pinned sources and production
defaults are unchanged; build hashes are in the remote `logs/` directory.

## Reproduction and gates

Run `python3 prepare.py`; `generated.sha256` checks all generated inputs and
initializers. `build.pbs` uses the previously built HYPRE dependency and
the isolated pinned code trees. The remote root is
`/sqfs/work/K2513/u6c645/wor229_20261210/crosscode_matched_weak_20261225`.

Initial 1-rank/64³ smoke: build `1955537.sqd`; first smoke `1955557.sqd`
completed Athena++, RAMSES, and MPI-AMRVAC. CASTRO's AMReX input parser
rejected `1.d-15`, so that job was stopped and its CASTRO-only retry
`1955565.sqd` completed after changing the spelling to `1.e-15`.
Validation `1955566.sqd` used the four initial output fields at time zero:
all have 262,144 cells, positive fields, and exact density/gas-energy
initialization to floating-point precision. The radiation-energy means are
Athena++/RAMSES `0.6603514863673`, MPI-AMRVAC `0.6603515617092`, and
CASTRO `0.6603542232534`. The small differences come from each code's
compiled physical constants and AMRVAC's literal precision. The remote
receipt is `validation/smoke_1955557_1955565/initial_validation.json`.

The 64-rank 1-node, 2-step geometric pilot `1955567.sqd` completed all four
codes with exit 0. Its raw outputs remain for field checks. Long 1-node
pilot `1955572.sqd` ran its Athena++ section successfully, but its RAMSES
section stopped after 3 steps because the short pilot's `tout=0.0002` remained
in the first generated long input. That section is invalid and is retained in
the run inventory. The corrected long RAMSES input sets `tout=0.0091`; its
standalone repair pilot is `1955573.sqd`. The remaining MPI-AMRVAC/CASTRO
sections of `1955572.sqd` were left to complete. Confirm both jobs' scheduler
state and receipts before any multi-node or repeated submissions. The long
series suppresses large output files. Run `python3 aggregate_long.py` after each completion; it writes
`long_runs.csv` and `long_median_iqr.csv` and never discards slow valid runs.

Next gates: confirm 91 total/90 timed steps for each code, RAMSES's actual
final time, absence of large final files, peak memory and convergence, and
the full-grid state/energy checks. Then submit independent allocations for
each size, alternating code order between allocations. Target 10 valid
allocations per size, with the first 5 reviewed before expanding to 64
nodes. Retain failed runs separately and report median and IQR. Record
allocation-level node-hours; do not combine this series with the earlier
oblique-wave or publication Athena++ receipts.
