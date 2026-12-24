# SQUID comparison-only HD+FLD pilot

This is an isolated follow-up to WOR-229 and WOR-233. It does not alter the
publication source, production defaults, manuscript, or adopted figures.

## Fixed source inventory

| Code | Source |
| --- | --- |
| Athena++ publication baseline | `54494e9ee31c8abf87e2a7b9429748516383dd5d` |
| RAMSES FLD public development fork | `e38adbe97cdf1b21412149890c8445d305e50261` |
| MPI-AMRVAC | `574fc6e3f76be669bcb066fd2ea10accfa06ab90` |
| CASTRO 24.12 | `bd282c1598bd63c838a911fc78e16acebf3da61a` |

Remote SQUID root:
`/sqfs/work/K2513/u6c645/wor229_20261210/crosscode_squid_20261224`.
Source overlays and inputs come from the independently validated oblique-wave
comparison in `/mnt/d/output/simulation/fld_compare_20261221/linear_wave_20261224`.
The transfer archive SHA-256 is
`e1cf7b306fd9d3f182dc3f71e9e0a0c0e1c8abaf1c7fd43c874d23bc056d1972`.

The previous SQUID HD+FLD weak benchmark uses a different periodic LTE sine
initial state and fixed time step. The oblique wave is the practical first
cross-code pilot because all four initializers and analytic checks already
exist. No direct timing ratio to the prior weak series is meaningful. The
requested primary comparison is now weak scaling: 64 MPI ranks/node,
256^3 cells/node (262,144 cells/rank), and constant physical cell width and
Fourier wave vector. The grid is 256x256x256 (1 node), 256x256x512 (2),
256x512x512 (4), and 512^3 (8). The domain is tiled with the same periodic
wave and all runs target the same physical time. The block codes use 32^3
cells/block. RAMSES's input only accepts a cubic root grid, so its connected
mesh series is 1 and 8 nodes. The 2 and 4 node cases contain Athena++,
MPI-AMRVAC, and CASTRO only. The RAMSES comparison-only initializer uses the
original fixed physical wave length when its domain doubles. At 1 node this
is mathematically identical to the original initializer. This edit and the
rebuilt binary are hashed separately. Native solver and CFL settings remain
unchanged. These are single-allocation pilots; repeated allocations are
needed before reporting medians and IQRs.

The exact weak and natural-series input files are checked in under
`inputs/weak_n*` and `inputs/natural_n*`. Verify them with
`sha256sum -c weak_inputs.sha256` and
`sha256sum -c natural_inputs.sha256` from this directory.

RAMSES's public fork is not the historical RAMSES FLD release. AMRVAC's
compiled radiation constant gives an equilibrium radiation energy 2.94%
higher than the other three implementations. Thus the campaign measures a
common practical specification with documented differences. Wall times alone
do not establish equal-accuracy speed rankings.

## Status

- 2026-12-24: checked current SQUID jobs; no cross-code jobs were running.
- Cloned the pinned RAMSES, MPI-AMRVAC, and CASTRO sources into the isolated
  remote directory and fetched CASTRO's pinned submodules.
- Transferred the validated comparison-only initializers and 256^3 inputs
  through the existing interactive SQUID connection; archive hash verified.
- Built RAMSES, MPI-AMRVAC, and comparison-only Athena++ in PBS jobs
  `1953086` and `1953107`. The first RAMSES build (`1953083`) stopped because
  SQUID GNU Fortran 8 rejects `-fallow-argument-mismatch`; this flag was
  removed only from the isolated RAMSES Makefile. CASTRO uses HYPRE 2.33.0,
  built from pinned source `d3243638e7dee5208cb4ea643610fa9bdb74123b`.
  The first CASTRO build (`1953087`) needed the 24.12 spelling `Opacity_dir`
  in the comparison-only Makefile; the second (`1953146`) needed a clean
  generated-header directory. Build `1953236` exposed HYPRE's `lib64` install
  path, and retry `1953263` completed after linking `lib` to `lib64`.
- The generated 64^3 one-rank smoke inputs and 256^3 strong-scaling inputs
  are in `inputs/`, with SHA-256 values in remote `inputs.sha256`.
- Pilot `1953267` stopped before advancing because the first generated Athena
  input joined `<meshblock>` and `<hydro>` on one line. Fixed the newline in
  `make_inputs.py`; in retry `1953301`, Athena++ reached the exact target
  time with maximum normalized field L2 error 0.02452, but RAMSES loaded its
  default initializer because the build used a wrong relative `PATCH` path.
  The corrected RAMSES build `1953321` compiled
  `../patch/eigenwave/condinit.f90`. Pilot `1953327` ran all four codes, but
  CASTRO's initial normalized L2 error was 0.00324: its initializer still
  carried physical constants from the newer CASTRO 26.12. Build `1953345`
  substituted the recorded 24.12 units from `setups/` in the isolated
  `wave_parameters.H`.
- Four-code pilot `1953351` completed and field analysis `1953361` passed.
  All codes reached time 0.06240959322508916 within roundoff; initial
  normalized L2 errors were at most 1.6e-9, and total-energy drift magnitudes
  were at most 2.1e-12. The 64^3 final errors differ substantially, including
  AMRVAC 0.14185; these one-rank timings are smoke measurements, not the
  requested scaling series. See `pilot_summary.csv` and the remote raw logs.
- Fixed 256^3, 64-rank, one-node run `1953366` finished all four codes and
  serves as the first weak-series baseline. Launcher wall times were 60.71 s
  (Athena++), 471.35 s (RAMSES), 728.77 s (MPI-AMRVAC), and 237.25 s (CASTRO).
  Analysis job `1953467` verified all four fields. They reached the target
  time with maximum normalized field L2 errors 0.00700 (Athena++), 0.00303
  (RAMSES), 0.04087 (MPI-AMRVAC), and 0.00704 (CASTRO). AMRVAC's radiation
  background offset is documented above. Mean total-energy changes were
  below 3.6e-13 in magnitude for all four runs.
- Generated weak inputs and hashes with `make_weak_inputs.py`. Submitted
  comparison-only RAMSES rebuild `1953473`, 2-node three-code pilot `1953474`,
  and 4-node three-code pilot `1953475`. RAMSES build finished and the 8-node
  four-code pilot `1953476` was submitted. The n2/n4 pilots are capped at 2 hours each;
  n8 will be capped at 3 hours. These wall limits bound the initial new
  allocation cost at 4+8+24=36 node-hours (the build adds 0.5 node-hour).
- Run `python3 aggregate_weak.py .` on SQUID to regenerate
  `weak_runs_summary.csv` from raw receipts; it keeps every completed run,
  records source/input/binary hashes, and reports single-run weak efficiency
  without presenting it as a median.

## Completed first weak pilot (2026-12-24)

All requested follow-up allocations finished with exit code 0 and a
`complete.txt` receipt: 2 nodes `1953474.sqd`, 4 nodes `1953475.sqd`, and
8 nodes `1953476.sqd`. All used 64 MPI ranks/node and 262,144 cells/rank.
The process wall times, including initialization and output, are:

| Code | 1 node | 2 nodes | 4 nodes | 8 nodes | 8-node T(1)/T(8) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Athena++ | 60.71 | 74.46 | 84.21 | 80.91 | 0.7503 |
| RAMSES | 471.35 | — | — | 504.00 | 0.9352 |
| MPI-AMRVAC | 728.77 | 754.10 | 784.63 | 863.12 | 0.8443 |
| CASTRO | 237.25 | 304.59 | 355.39 | 439.30 | 0.5401 |

These are one allocation per size. The codes take different step counts
(19, 56, 42, 34 respectively); absolute wall times do not rank solver
quality or speed at equal accuracy. The n2/n4/n8 runs all wrote their expected
final outputs; full-field error analysis of those larger outputs is still
pending. The three new allocations consumed 0.62944, 1.36000, and 4.19778
node-hours based on their own start/complete timestamps, total 6.18722.
See `weak_runs_summary.csv` and `weak_allocation_summary.csv` for every run,
including SHA-256, start/end, and scaling ratios. No valid slow run was removed.

The 75.0% Athena++ value above is a full-process number for only 19 steps.
Controlled job `1953916.sqd` enabled the built-in synchronized wall timer:
the 18-step 1→8-node efficiency was **98.43%**, while large HDF5 output
added 4.69 s at 1 node and 24.06 s at 8 nodes. See
`athena_scaling_diagnosis_20261224.md` and
`athena_wall_diagnostic_summary.csv`; the earlier 90-step publication-series
8-node weak efficiency was 96.08% on its different physical problem.

The earlier 32^3 block setup was inherited from the fixed-grid strong pilot.
For a natural weak-series configuration, `make_natural_inputs.py` creates a
separate input-only series with 64^3 blocks/grids in Athena++, MPI-AMRVAC, and
CASTRO. For CASTRO it also restores the source defaults
`castro.init_shrink=1.0` and `castro.sum_interval=-1`; the first weak input
had 0.1 and 1. Solver and CFL settings are otherwise retained, including
CASTRO's 1e-11 radiation tolerance. Input hashes are in
`natural_inputs.sha256`. The one-node numerical gate is job `1953881.sqd`.

Separately, WOR-229's all-rank receipt scanner `1952661.sqd` was still
running at 19:09 JST. Its checkpoint advanced from 364 to 367 CSV lines
between 19:01 and 19:07 while scanning the large 64-node jobs. It used
about 1.5 GB of memory and had no scheduler OOM indication; the low CPU/wall
ratio is consistent with many individual filesystem reads. This independent
job was not modified or stopped.

The inexpensive metadata checker `validate_weak_metadata.py` passed 14/14
attempted code/size runs; see `weak_metadata_validation.csv`. Full-field
analysis of the completed 2-node series is now running in separate job
`1953885.sqd`. It is a small-grid gate before scheduling analysis of the
4/8-node outputs. The natural-input n1 gate `1953881.sqd` remains running.

## 2026-12-24 22:29 JST follow-up

The natural-input n1 gate `1953881.sqd` finished all four codes with exit 0.
Field analysis `1954254.sqd` confirmed the common target time, initial-field
accuracy and energy conservation. See `natural_runs_summary.csv`. The 64³
MPI-AMRVAC block took 1687.05 s versus 728.77 s with 32³ blocks in the
earlier allocation, with almost identical final L2 error. It is not being
expanded to multiple nodes. CASTRO's restored `init_shrink` default changed
the step count from 34 to 19 and wall time from 237.25 to 119.23 s; its final
maximum normalized L2 changed from 0.00704 to 0.00734. Those are separate
input-setting results.

The `natural_selected_runs` pilots `1954269`–`1954272` finished Athena++
and CASTRO at 1/2/4/8 nodes with 64³ blocks/grids. Process walls including
I/O are in `natural_selected_runs_summary.csv`. Independent field-analysis
jobs `1954295`–`1954298` are still running. Initial first-series 4/8-node
field analyses are `1954255`/`1954256`. Regenerate the selected raw table
with `python3 aggregate_weak.py . --series natural_selected`; the script also
writes a median/IQR table once validated repeats are available. The first
series and new input series must remain distinct. Detailed status and next
steps are in `../status_review_20261224.md`.

## 2026-12-25 final pilot field checks

The old 4/8-node field-analysis jobs `1954255`/`1954256` and the selected
1/2/4/8-node jobs `1954295`–`1954298` all wrote completion receipts. Re-run
`python3 aggregate_weak.py . --series weak` and the corresponding
`--series natural_selected` to produce the checked raw CSVs and the
single-allocation summary CSVs. All 14 old and eight selected code-size
runs have exit zero, target time within 1e-10, final-field normalized L2
records and absolute mean total-energy drift at most 3.72e-13. The latter
summary names its Q1/Q3 columns for a future repeated series; each current
group has only one allocation, so no dispersion estimate is available.
See `../status_review_20261225.md` for all results and interpretation.
