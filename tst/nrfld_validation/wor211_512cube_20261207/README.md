# WOR-211: 512³ radiation-pulse and static-equilibrium verification

Status: all three 512³ production cases reached the original physical end
time and passed solver and final-field verification. See `RESULTS.md` for
the measured scientific results and paper handoff. This directory also
preserves the fixed-code inputs, resource pilots and restart driver. Pilot
numbers remain capacity estimates, **not** scientific verification results.

## Fixed source and problem

The independent worktree was checked at commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d` with `HEAD:src`
`62db17d416cd7f2e733b134d95f939a7c33746cf`. The XD source archive
SHA-256 is `ea66fc51e9f7c4e85d6c9b2129ef013dc4aca7106ca2e108f3fbec823fdd2632`;
all 462 `src/` files passed the archived checksum inventory. The optimized
double-precision MPI/HDF5 binary SHA-256 is
`9fd3d9bc42bdc001cb578b42022f058b603697188512b93dd87fcc2498706ce5`.
It uses the accepted adiabatic `nrfld_advect_radiation_pulse` PGen, Intel
oneAPI compiler 2025.1.1, MPI 2021.15, `-O3 -ipo -xhost`, Cartesian geometry
and native Newton–FGMRES+MG. The original `src/` tree and TeX are untouched.

The accepted pulse has the same Gaussian in x, physical parameters, x-domain
and 2 cm x-cell width as the old 512×4×4 run. Both transverse directions
are extended uniformly to 512 cells over `[-512,512]` cm. Static and moving
background speeds are 0 and 10⁶ cm/s. The unchanged physical end is code
time 906.75278, approximately 4.80056×10⁻⁵ s. The static-equilibrium case
extends the old 64×64×4 xy radial state uniformly in z to 512³, preserving
the 1024 cm xy box and physical end code time 1888.84724652487, or 10⁻⁴ s.
All cells and production MeshBlocks are cubic; boundaries are periodic.
Accepted `1e-8` nonlinear and `1e-10` outer linear settings and the native
FGMRES inner target remain unchanged.

The generator `make_inputs.py` materializes the three physics inputs from
the accepted validation templates. `make_production_inputs.py` selects
32³ cubic MeshBlocks, final-time field output, and restart checkpoints.
Those changes are output/placement choices, not solver changes. Full uov
fields are written only at the physical end; 1D pulse slices and full static
prim fields are also written then. The history remains every 10 cycles.
The `performance` recorder is disabled for long jobs to avoid per-rank
multi-gigabyte step arrays; the short pilots use it for exact step timing.

## Resource pilots and launch record

Build job 357739 produced the fixed binary and passed source checks but its
first 64³ diagnostic stopped before initialization because the generated
input lacked a `performance` block. Another precompute diagnostic, 357746,
found a missing output-control key. Corrected diagnostic job 357748 completed
all three short cases. Neither failed precompute attempt is used as a
scientific or performance result. The full 512³ pilots 357751 and 357762
each completed all three four-step cases; every Newton status converged,
no relaxed/backup acceptance occurred, and all FGMRES true residuals passed
their configured target. Restart preflight 357775 advanced a small pulse
from three to six cycles using the exact same binary and a saved restart.

| Pilot placement | Pulse static s/step | Pulse moving s/step | Static s/step | Peak rank RSS static/moving/equilibrium MiB |
| --- | ---: | ---: | ---: | --- |
| 8 nodes, 512 ranks, 64³ block | 3.022 | 2.857 | 0.289 | 810 / 811 / 672 |
| 20 nodes, 2048 ranks, 32³ block (2/rank) | 1.009 | 1.004 | 0.102 | 380 / 381 / 325 |

The two layouts gave the same initial timesteps and Newton counts: pulse
static `dt≈0.01214` with 2 Newton iterations; moving `dt≈0.01201` with 2;
static equilibrium `dt≈0.01219` with 0. Initial-step estimates are about
74,700/75,500/154,900 steps to the original end times. At the 20-node
pilot rate, compute-only estimates are approximately 21/21/4.4 hours.
Evolution, history I/O and final field output may alter them. The 20-node
placement was chosen for full verification, not as a published strong-scaling
measurement. The pilot archives are in `raw/`; the exact production inputs
and scripts are alongside this report.

Production stage-0 jobs were 357780 (static equilibrium), 357781 (static
pulse), and 357782 (moving pulse). Each used 20 XD2000 nodes,
2048 MPI ranks bound to cores, and 32³ blocks, and has an 8-hour Slurm
limit. Athena's 6.5-hour wall-time alarm writes a restart and the driver
submits the next stage automatically. Only reaching the original physical
`tlim` writes `complete.txt`. A failed convergence or missing restart stops
the chain. The raw XD path is
`/work/mizutaniks/wor211_512cube_20261207/production/`.

## Scientific acceptance and Figure 10 data

All three jobs reached the original end time. We ran
`audit_stage_logs.py` on each case to check every stage's termination,
Newton/FGMRES convergence and true residuals. We then ran
`analyze_512cube.py` on the three final full-volume HDF5 files. It streams
the full double-precision HDF5 fields block by block to check finite,
positive thermodynamic fields and transverse uniformity. For the pulse,
compare volume-averaged x profiles after shifting the moving result by
`v0*t` and subtracting `v0` from its x velocity. Save Figure-10-compatible
profiles and relative differences, including the old 512×4×4 metrics as
separate comparison data. For static equilibrium, evaluate maximal speed,
Mach number, pressure balance, z uniformity, mass/energy conservation and
drift against the analytic initial state. Report any failed or incomplete
case explicitly. The full 512³ analysis passed and the new Figure 10
candidate is available in `analysis_512cube/`. No paper TeX was edited here.
