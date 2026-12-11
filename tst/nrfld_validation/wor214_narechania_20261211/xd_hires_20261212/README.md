# WOR-214 high-resolution runs on XD (2026-12-12)

The solver source is the pinned NR-FLD implementation at commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d` (fixed `src` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`), with only the
verification PGen from this branch. No production solver or default was edited.

- Remote root: `/work/mizutaniks/wor214_wave_hires_20261212/`
- Source package SHA256: `e52d7858fe9f958491e6d60297c813fde5f8b7aad3de371143ac64bc17cd3269`
- Initial input package SHA256: `a339c9546f37880b23a836d112822370d541e12d00c96eb3bc1829ccf9897709` (the later fixed-N timestep input is recorded separately in its run directory)
- XD Intel MPI binary SHA256: `406d35c718a952a4300e3d5f38a24645a9bb59947397e45cbea1169310e45ea0`
- Verification PGen SHA256: `e58266e463b4a57705335504d12dbfb1197ab25d13bc93f4dccba118784c968c`
- Modules: `tbb/2021.11 compiler-rt/2024.0.2 oclfpga/2024.0.0 compiler/2024.0.2 mpi/2021.13 hdf5-parallel/1.14.5`
- Build: `python3 configure.py --prob=nrfld_narechania_wave --coord=cartesian --eos=adiabatic --flux=hlld_fld -b -nrmgfld -mpi -hdf5 -h5double`, then `make -j8`.
- All runs use eight MPI ranks, one wave period, amplitude `1e-5`, and the same
  physical states and solver tolerances as the original N=64/128 series.
  `dt_cap` is 0.0005 for N=256 and 0.00025 for N=512; output interval is
  0.025 code time. These simultaneous changes in `N` and `dt_cap` do not by
  themselves isolate spatial convergence.

The existing strong-radiation fast N=256 run was reused. Job `362850` was the
weak-radiation fast N=256 pilot; array `362851` covers the other eight runs.
Job `362875` is the N=512 strong-fast fixed-grid timestep check (`dt_cap=0.00008`),
submitted with an `afterok:362851` dependency. The standard N=512 run has
`dt_cap=0.00025`, while the CFL timestep is smaller; reported comparisons use
the actual mean timestep `period_code / cycles`.
All eight array tasks and job `362875` completed with exit code 0. At fixed
N=512 the measured strong-fast damping-rate excess fell from 0.9096% to
0.4397% when the mean timestep was reduced from about 0.000166 to 0.000080.
Job `362848` failed before the build because the initially chosen module
environment required an unavailable `vtune` module. Job `362849` was canceled
while pending so the pilot could use the idle debug node. Neither produced a
solver result. The working module list is recorded in each run directory.

Each successful run stores its input, setup JSON, raw HDF, full stdout/stderr,
Slurm job description, module list, resource report, and SHA receipts. The
completed runs are copied to local
`/home/kosuke/simulation/wor214_narechania_runs_20261211/` before analysis.
