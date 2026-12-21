# High-resolution fast/slow extension (2026-12-22)

XD root: `/work/mizutaniks/wor214_oblique3d_20261221/`. This extends the completed rectangular oblique 3D runs. The physical state, wavevector, eigenvectors, amplitude `1e-5`, RK2 transport, NR-FLD tolerances, and pinned production binary are unchanged.

## MeshBlock pilots

- Job 369763 (`M-test-a`, one node, two sequential runs): `N1=192`, strong fast and strong slow, CFL 0.2, `16^3` baseline versus `32^3` MeshBlock. Both completed. Differences in fitted `(gamma, omega)` in code units were `(1.446205e-6, 1.292138e-7)` for fast and `(9.350771e-8, 1.021314e-7)` for slow. The initial/final Fourier ratios, conservation, and divB were also consistent. The small difference is far below the pre-existing discretization error.
- Job 369772 (`M-test-a`, one node, two sequential runs): cubic `64^3` strong fast with `32^3` and `64^3` MeshBlocks versus the prior `16^3` baseline. Check `sacct`, `complete.txt`, and fitted Fourier values before using `64^3` in the high-resolution series.

## Proposed measurement series

- `N1=768`, grid `(768,384,256)`, `32^3` MeshBlocks: strong/weak × fast/slow, CFL `0.2, 0.1, 0.05`. The 12 runs are listed in `runlist_768.txt` on XD and execute sequentially in one eight-node `M-large-a` job 369782. This fixed-grid three-step series measures the time order, then permits `dt -> 0` extrapolation for spatial error.
- `N1=1536`, grid `(1536,768,512)`, planned `64^3` MeshBlocks if job 369772 passes: all four magnetosonic modes, CFL `0.2, 0.1` if resources permit. Two-step extrapolation assumes the time-one result established at lower resolution; it does not independently measure time order at `N1=1536`. Group multiple runs per allocation.

`prepare.py` now accepts `--meshblock` and `--hdf-count`; defaults reproduce the prior input. At `N1=768`, the CFL 0.2 run in each mode writes initial/final HDF for profiles and the other CFL runs write HST only. At `N1=1536`, HST is the raw Fourier history and no HDF is requested to keep I/O manageable. The `analyze.py` profile reader accepts either two or five HDF snapshots. Every completed run records its input/setup SHA, source/binary SHA, Slurm metadata, resources, logs, and `complete.txt`; failed runs retain `failed.txt` and logs. The job script is `run_extended.sbatch`.

The existing report and paper candidate figures are not updated until jobs complete and their analysis passes validation. The N-series at constant CFL is a combined spatial/time error; infer time order at fixed `N1` before comparing the extrapolated values across resolution.
