# WOR-216: 32^3 cells/MeshBlock memory comparison

## Setup

The publication solver and defaults were not edited. This is a matched
verification run of the existing fixed-medium Gaussian problem on one XD2000
P-debug node, with 64 MPI ranks. The exact source used for the binary is the
verification pgen commit `a959caa90a320c1327eab779f3da63eb8127a54c`;
binary SHA-256 is
`93424365c1e5df63ea2bfa68870041dfb163f6d7fd06c6c267faaad104be70a4`.
All three cases use 32^3 cells/MeshBlock, double precision, the same
Gaussian centered at (0.5,0.5,0.5), rho(x)=1/[1+0.5 cos(2 pi x)],
`hydro/active=fixed`, constant opacity, fixed flux limiter 1/3, 120 steps of
dt=0.00025, and t=0.03. The native Newton–FGMRES+MG settings and 1e-10
Newton/FGMRES tolerances are identical. SMR refines the central
[0.25,0.75]^3 slab in each direction by a factor of two.

| Grid | Active cells | Blocks | Slurm step MaxRSS | L1 vs analytic BE cell average | Wall s/step |
|---|---:|---:|---:|---:|---:|
| Uniform 128^3 | 2,097,152 | 64 | 9.55 GiB | 1.3512e-7 | 0.1188 |
| SMR 128^3→256^3 | 3,932,160 | 120 | 15.16 GiB | 3.6812e-8 | 2.2110 |
| Uniform 256^3 | 16,777,216 | 512 | 45.38 GiB | 3.3836e-8 | 1.2275 |

SMR uses 23.4% of the finest uniform active cells and 33.4% of its measured
Slurm step MaxRSS, a 66.6% memory reduction. Its L1 is 8.8% larger than
uniform 256^3 and 3.67 times smaller than uniform 128^3. The SMR run is
1.80 times slower than uniform 256^3 under this setup. Thus this is a
memory/accuracy benefit, not a wall-time benefit. Wall uses the maximum of
64 rank timers over 115 measured steps after five warm-up steps, excluding
the output timer. There is one full run per grid, so wall variation is not
estimated. Pilot 2- and 6-step Slurm MaxRSS for the SMR and uniform 256^3
cases agrees with the respective full-run values to within 0.5%.

All full runs reached 120 steps, wrote the final HDF, had positive Er,
unchanged density, relative total Er drift at most 1.6e-15, and 120/120
Newton and FGMRES convergences. Maximum reported true linear residual was
below 1e-10. Initial HDF matches the analytical cell average at about 1e-15.
The calculation was then followed by a `double free or corruption` during
process termination, returning MPI exit code 255 for all three grids. The
pilot runs show the same post-computation symptom. A small gdb trial did not
progress beyond launch and was canceled. The precise cause is undetermined;
the numerical completion and process-exit failure are recorded separately.

Raw input files, per-rank logs/timers, final HDF, Slurm scripts/accounting,
binary/input hashes, numerical CSV, figure, and self-contained Japanese HTML:

`/mnt/d/output/simulation/wor216_mb32_memory_20261218/`

Primary job `367273`; two pilot jobs `367269`, `367271`; canceled diagnostic
job `367278`.

Reproduction: use `prepare_mb32_memory.py` to regenerate the matched inputs
from the fixed-medium base input, run the archived Slurm scripts, retrieve
`sacct` output, then execute `analyze_mb32_memory.py` from this directory.
