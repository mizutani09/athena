# SQUID paper timing handoff (2026-12-24)

This directory contains independent SQUID timing inputs, scripts, and reduced
receipts for the fixed Athena++ NR-FLD publication source. It does not modify
the publication `src/`, solver defaults, adopted figures, or paper text.

## Provenance

- Source commit: `54494e9ee31c8abf87e2a7b9429748516383dd5d`.
- `src/` tree: `62db17d416cd7f2e733b134d95f939a7c33746cf`.
- SQUID source archive SHA-256: `ea66fc51e9f7c4e85d6c9b2129ef013dc4aca7106ca2e108f3fbec823fdd2632`.
- Original weak input SHA-256: `36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`.
- HD+FLD input SHA-256: `617918c0d98619b3e63d632069ddabf99332fb63e001da52f9ad20ea77d9927f`.
- SMR5 input SHA-256: `0df366eed9e7935e9a4aa24972e992de3013deccd6d341246c5976bcdc020bb3`.
- Remote directory: `/sqfs/work/K2513/u6c645/wor229_20261210/paper_port_20261224`.

The HD+FLD input differs from the original weak input only in its title and
magnetic components `b1=b2=0`; the nonmagnetic binary omits magnetic fields.
It is a different physical case from MHD+FLD. The old HD binary ignores the
magnetic parameters in the original input, so it has the same nonmagnetic
initial state. All runs use the original 64-rank/node placement, 64³ cells
and one MeshBlock per rank, fixed `dt=1e-4`, one warm-up and 90 timed steps.
The new binary uses the same Intel icpx/mpiicpx `-O3`, BaseCPU/2025,
`hdf5/1.12.3.mpi`, one OpenMP thread, and core MPI pinning. `-nrmgfld`
selects the FLD-compatible HLLC flux. The build and each run save module,
compiler, MPI wrapper, input/binary hashes, nodefile, rank placement, all-rank
timers and `/usr/bin/time` RSS files.

The SMR5 fixed hierarchy comes from WOR-223's cosine diffusion input and
the publication PGen `nrfld_diff_amr_interface`. It has 128³ root cells,
16³ cells/block, five nested refinement levels, 2,752 leaf blocks, and
11,272,192 active cells. The solver uses 1e-10 targets, `only_rad=true`,
no matter-radiation exchange or radiation force, and the explicit HD update
remains active. Each run uses one warm-up and 10 timed steps at 64 ranks/node
for 1/2/4/8 nodes. The source and input are fixed across those scales.

## Commands

On SQUID, from the remote directory above:

```bash
qsub build_hd_fld_pilot.pbs
qsub build_smr5_pilot.pbs
qsub run_hd_fld_n1.pbs      # likewise n2/n4/n8/n16/n32/n64
qsub run_smr5_n1.pbs        # likewise n2/n4/n8
python3 reduce_new.py
```

`reduce_new.py` produces `new_runs.csv` and `new_summary.csv`. Incomplete or
failed allocations stay in the run inventory without a fabricated wall time.
`scan_new_allrank.py` reads the complete raw rank receipts on a compute node
and produces `new_allrank_runs.csv`. Existing HD/MHD/MHD+FLD 20-allocation
weak data are reaggregated locally with `aggregate_weak.py`, while
`scan_weak_allrank.py` reads all raw rank files on SQUID. The two weak datasets
were measured on different days and allocations; ratio of their medians is
not an allocation-paired speed ratio.

The chapter-level CSVs are generated with:

```bash
python3 aggregate_weak.py
python3 summarize_smr5.py
python3 reduce_gaussian.py
python3 reduce_practical.py
# After every HD+FLD scale has ten PASS allocations and the all-rank scan ends:
python3 summarize_hd_fld.py
python3 make_four_series_handoff.py
```

`weak_runs.csv` retains all 420 old complete variant runs;
`weak_pairs.csv` has the 140 allocation-matched MHD/MHD+FLD pairs;
`weak_summary.csv` holds the seven-scale medians and quartiles.
`new_runs.csv` is the new HD+FLD and SMR5 inventory, including failures.
`hd_fld_runs.csv` and `hd_fld_summary.csv` are the final new weak-scaling
handoff. `weak_four_series_plot_ready.csv` combines four variant summaries
for a median with Q1–Q3 plot while labeling the old and new cohorts.
`smr5_runs.csv`, `gaussian_runs.csv`, and `practical_runs.csv` are
the remaining chapter-level inventories. The separate validation CSVs
document output-bearing checks; `paper_handoff_20261224.md` gives short
paper-facing replacement values and limits.

`python3 build_status_html.py` regenerates the offline
`squid_performance_status_20261224.html` dashboard from the CSVs in this
directory. The dashboard is a dated snapshot: update the queued-job IDs in
the builder after checking SQUID, and rerun the reducers before regenerating
it when the 4096-rank cohort finishes.

All plots and paper values should use the median of valid complete runs,
with inclusive Q1–Q3 whiskers. The rank-zero complete-step timer is the
existing weak-scaling figure's measure. Throughput is evaluated per run as
`64**3 / step_seconds`, then reduced. Strong-scaling speedup uses the same
fixed hierarchy and `T(1)/T(N)`; efficiency divides by `N`. All-rank maximum
RSS is a per-process peak; it is not a simultaneous node-memory total.

## Timing boundaries

`src/utils/performance_timer.hpp` starts after warm-up and barriers only at
the beginning of the timed window. The main loop's timer regions are mutually
exclusive. `explicit_integrator` wraps the explicit task list, `fld_solve`
wraps `Solve_general` and result handling, and `fld_sync` follows separately.
`complete_step` also includes prepare, finish, other, AMR, and output work.
Rank-zero and maximum-rank times are kept separate. The MHD+FLD minus MHD
complete time cannot be assigned entirely to the implicit solve.

## Run inventory and caveats

- Old trio: 140 complete allocations and 420 variant runs, with two separate
  uncompleted FLD attempts, under `results/aggregate/` in the parent folder.
  No MHD-only extra attempts enter the 420-run cohort.
- New HD+FLD build: `1952466` failed before compilation because of a wrong
  PGen path; `1952468` failed at configure because the CLI flux name was
  wrong. Both setup errors were corrected. `1952470` passed 1- and 64-rank
  pilots. These failures are not performance observations.
- Full HD+FLD: first 64-rank allocation `1952478` passed. The first 128–4096
  rank sweep is `1952493`–`1952498`; repeat job IDs are in the remote
  `submit_hd_fld_repeats{1,2,3}.log` files. One 256-rank run,
  `1952648`, stopped at the 600-second trial cap after 88 of 91 cycles.
  It remains in the failure inventory; the same-condition replacement is
  `1952700`. The old failed job's root cause is not established.
- SMR5: build/pilot `1952479` passed; first full sweep `1952482`,
  `1952500`–`1952502`, with repeats in `submit_smr5_repeats.log`. All twenty
  strong-scaling allocations passed.
- WOR-221 Gaussian: `1952596` passed thirty first-solve one-rank launches;
  `1952600` passed twenty eight-rank complete-step launches. The timing
  build uses clock-only probes; history is collected by a distinct build.
- WOR-221 practical 3D: `1952610` completed fifteen MG runs and fifteen
  unpreconditioned trials; all MG runs converged, and all unpreconditioned
  runs reached the common 400-iteration cap. Output-bearing field validation
  is in `practical_field_validation.csv`.
- Old SQUID 256/512-node jobs `1880941`/`1880942` remain held and untouched.

The 1-rank and 64-rank HD+FLD pilots confirmed normal Newton/FGMRES
convergence and produced every rank's timer. The 64-rank pilot writes a short
field output for correctness checks. The full 90-step benchmark suppresses
final field output, so its fieldwise and conservation checks must use that
separate output-bearing validation rather than infer them from a timing JSON.
SMR5 history files contain initial/final mass, radiation volume, and peak
radiation energy; they allow consistency checks across node counts.
The full HD+FLD 90-step jobs suppress final field and history output, so
their final conservation is not inferred from timer receipts. Every complete
run is checked for converged Newton steps and true FGMRES residuals; the
output-bearing pilot provides the field and conservation check.

As of 2026-12-24 22:29 JST, all ten HD+FLD allocations at each of seven
weak-scaling sizes have completed. `reduce_new.py` regenerated 70 valid
HD+FLD rows in `new_runs.csv`; 64-node rank-zero median complete-step time is
1.480739 s with Q1–Q3 1.475740–1.484254 s, giving 92.25% weak efficiency.
The old trio all-rank scan `1952661` completed all 420 variant rows and is
incorporated into `weak_runs.csv`/`weak_summary.csv`. The HD+FLD all-rank
scan `1954259` is running. See `../status_review_20261224.md` for the current
inventory and remaining gates.

On 2026-12-25 JST, scan `1954259` completed 70/70 all-rank rows. The copied
`hd_fld_allrank_runs.csv` has SHA-256
`3f9b79c01f159f0af48764fdac74482f2e1e0b35185f5bd538afc52028c66467`.
`summarize_hd_fld.py` and `make_four_series_handoff.py` regenerated the final
HD+FLD and four-series CSVs. See `../status_review_20261225.md` for the
current inventory and final memory statistics.
