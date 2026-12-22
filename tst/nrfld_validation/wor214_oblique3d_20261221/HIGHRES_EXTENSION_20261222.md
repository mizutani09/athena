# High-resolution fast/slow extension (2026-12-22)

XD root: `/work/mizutaniks/wor214_oblique3d_20261221/`. This extends the completed rectangular oblique 3D runs. The physical state, wavevector, eigenvectors, amplitude `1e-5`, RK2 transport, NR-FLD tolerances, and pinned production binary are unchanged.

## MeshBlock pilots

- Job 369763 (`M-test-a`, one node, two sequential runs): `N1=192`, strong fast and strong slow, CFL 0.2, `16^3` baseline versus `32^3` MeshBlock. Both completed. Differences in fitted `(gamma, omega)` in code units were `(1.446205e-6, 1.292138e-7)` for fast and `(9.350771e-8, 1.021314e-7)` for slow. The initial/final Fourier ratios, conservation, and divB were also consistent. The small difference is far below the pre-existing discretization error.
- Job 369772 (`M-test-a`, one node, two sequential runs): cubic `64^3` strong fast with `32^3` and `64^3` MeshBlocks versus the prior `16^3` baseline. Both completed. Differences in fitted `(gamma, omega)` were `(4.302994e-5, 4.825361e-6)` for `32^3` and `(6.454458e-5, 7.237626e-6)` for `64^3` in code units. These are small relative to the coarse-grid gamma discretization excess of about 0.273. Conservation and divB stayed near roundoff. The cube pilot uses one MPI rank for the new block sizes, so its small nonzero differences include a changed reduction/solver path; do not claim bitwise identity.

## Proposed measurement series

- `N1=768`, grid `(768,384,256)`, `32^3` MeshBlocks: strong/weak × fast/slow, CFL `0.2, 0.1, 0.05`. The 12 runs are listed in `runlist_768.txt` on XD and execute sequentially in one eight-node `M-large-a` job 369782. This fixed-grid three-step series measures the time order, then permits `dt -> 0` extrapolation for spatial error.
- `N1=1536`, grid `(1536,768,512)`, `64^3` MeshBlocks: all four magnetosonic modes at CFL `0.2`, and both fast modes at CFL `0.1`. Strong fast CFL `0.2,0.1` then strong slow CFL `0.2` are listed in `runlist_1536_a.txt` and submitted as 21-node, 2304-rank `M-large-a` job 369794. Weak fast CFL `0.2,0.1` then weak slow CFL `0.2` are listed in `runlist_1536_b.txt` and submitted as 21-node, 2304-rank `M-large-a` job 369795. The first 20-node jobs 369785/369786 were cancelled before start: 2304 MeshBlocks on 2240 ranks would put a second block on only 64 ranks, increasing global step time. Both replacement jobs were pending at submission due the user's existing concurrent-job QoS limit. Two-step extrapolation for the fast modes assumes the time-one result established at lower resolution; it does not independently measure time order at `N1=1536`. The slow modes at this resolution have only a constant-CFL value until further runs are justified by actual timing.

`prepare.py` now accepts `--meshblock` and `--hdf-count`; defaults reproduce the prior input. At `N1=768`, the CFL 0.2 run in each mode writes initial/final HDF for profiles and the other CFL runs write HST only. At `N1=1536`, HST is the raw Fourier history and no HDF is requested to keep I/O manageable. The `analyze.py` profile reader accepts either two or five HDF snapshots. Every completed run records its input/setup SHA, source/binary SHA, Slurm metadata, resources, logs, and `complete.txt`; failed runs retain `failed.txt` and logs. The job script is `run_extended.sbatch`.

Dependent job 369796 (`postprocess_extended.sbatch`) runs after all three
large jobs, reduces every completed HST and builds `extended_compact.tgz`.
Dependent job 369805 (`postprocess_figures.sbatch`) then generates the
publication-style figures and a standalone Japanese HTML report under XD
`results_extended/`, with summary and time-extrapolation CSVs and the compact
archive. The first figure job 369789 was cancelled while pending to add those
CSV/archive copies; it did not start. Dependent jobs 369787/369791 were also
cancelled before start when the 1536 jobs were replaced; the site's Slurm
submission hook rejected an in-place dependency update. Figure job 369797 was
cancelled while pending and replaced by 369805: the dependency on reduction
job 369796 is now `afterany`, and the figure job reruns the HST analysis itself,
so a reduction packaging failure does not suppress figures. Optional archive
copying is guarded by file existence. The local worktree report and figures
must be refreshed from the completed compact archive before the WSL path is
given as the final high-resolution result.

The existing report and paper candidate figures are not updated until jobs complete and their analysis passes validation. The N-series at constant CFL is a combined spatial/time error; infer time order at fixed `N1` before comparing the extrapolated values across resolution.

## First completion audit and sequential-loop repair

On the first pass, `sacct` reported jobs 369782/369794/369795 as `COMPLETED`
with exit code 0, and reduction/figure jobs 369796/369805 also completed.
However, `extended_completed.csv` contained only three science runs: the first
run in each list (`strong fast N1=768 CFL=0.2`, `strong fast N1=1536 CFL=0.2`,
`weak fast N1=1536 CFL=0.2`). The job script streamed `RUN_LIST` through a
`while read` loop, and `mpirun` consumed that same standard input, so Slurm
success alone did not establish that all sequential runs were attempted.

`run_extended.sbatch` now reads the full list with `mapfile` before starting
MPI and redirects each `mpirun` standard input from `/dev/null`. Shell syntax
and a two-entry list traversal were checked. The three completed runs are
reused, with no duplicate solver execution. New lists first contained the 15
missing runs: 11 at `N1=768` and two in each `N1=1536` group. They were
submitted as 369970, 369971, and 369972. While the jobs remained pending,
one CFL 0.1 slow run was appended to each `N1=1536` group, making 20 planned
high-resolution runs in total and allowing two-point time extrapolation for
all four modes at `N1=1536`. The extra runs were prepared in the initial input
bundle and have the same pinned source and numerical settings.

Dependent reduction 369976 uses `afterany` on the three compute jobs, and
figure/HTML job 369977 uses `afterany:369976`. Earlier dependent jobs
369973/369974 were cancelled while pending to update the planned-run count;
neither performed work.

The first-pass figures/HTML were moved to
`results_extended_firstpass_20261222/` on XD, so they cannot be confused with
the final `results_extended/` directory that jobs 369976/369977 will
regenerate. Treat only run-local
`complete.txt` plus Slurm accounting and fitted CSV as a completed test.
