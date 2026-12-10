# WOR-216: 15-direction fixed-SMR diffusion rotation study

Status: **N=32 complete; XD N=64 full matrix and N=128 representative convergence runs in progress.** This report will be updated from the archived CSV before closure.

## Purpose and scope

The earlier WOR-216 45-degree oblique mode has equal x and y components. This independent follow-up uses a non-symmetric near-30-degree Fourier mode, rotates both the wave and the fixed slab normal among x, y and z, and compares uniform, SMR with tangential reconstruction, and SMR without tangential reconstruction. Production solver arithmetic, defaults, the publication TeX, and adopted figures are unchanged.

The verification-only source branch derives from publication commit `54494e9ee31c8abf87e2a7b9429748516383dd5d` (src tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). It adds signed integer Fourier modes and rectangular periodic boxes to the WOR-216 problem generator and read-only coarse/fine subface flux output to `src/nr_multigrid/NRFLD.cpp`. Verification source commit `d9331f38614f123f88246ac4919e6206c7170ecb`, src tree `5845c84a1ec42680a3df930ef2ad202994a5846b`. Later commits affect only scripts, data, and documentation.

## Geometry and reference

On a periodic box with lengths `L=(1,1.75,1)`, a fundamental Fourier mode `n=(1,±1,0)` has physical wavevector `k_i=2πn_i/L_i` and angle `atan(4/7)=29.744881°` from its primary axis. The box and wavevector are permuted over all coordinate axes. This gives the three axis controls and twelve signed tilted orientations agreed with the author. Exact 30 degrees would require an irrational box aspect ratio and cannot be represented with periodic, cubic cells and integer cell counts. The normal-axis SMR slab occupies `[0.25 L_normal,0.75 L_normal]` and spans the other two directions. Each orientation has one uniform-fine control and six SMR configurations (normal x/y/z × reconstruction on/off), thus 105 configurations per full resolution.

The root grid has N=32/64/128 cubic cells per unit length, i.e. `(N,1.75N,N)` for the reference tilted orientation. The uniform control has half the cell width everywhere; the SMR slab has one additional level. MeshBlocks are 8³ for N≤64 and 16³ for N=128. A same-resolution N=64 x+y/normal-x test with 8³ versus 16³ blocks produced **exactly the same final Er field** (`max |ΔEr|=0.0` on all finest-grid leaves). The initial radiation-energy cell average is exactly

`Er_bar = 1 + A [Π_i sinc(π n_i Δx_i/L_i)] cos(2π Σ_i n_i x_i/L_i)`, with `A=0.05` and background `E0=1`.

Constant opacity `κ=4`, fixed limiter `λ=1/3`, constant density, radiation-only diffusion, periodic boundaries, and no radiation force, thermal coupling, mixed-frame terms, or imposed gas motion are used. All full runs use 12 fixed steps `Δt=0.00025` to `t=0.003`. The native Newton–FGMRES+MG solver uses nonlinear and linear thresholds `1e-10`; tangential automatic retry is disabled. The main reference is the analytic backward-Euler cell average with the *measured* timestep sequence: `A_{j+1}=A_j/(1+D|k|²Δt_j)`, `D=0.06245676208333333`. The global absolute L1 and L2 errors are leaf-volume weighted. Coarse, fine, and interface-band errors are archived separately.

The orientation groups are compared only when the complete physical and discrete problem maps under an axis permutation/reflection: box lengths, wavevector signs, slab normal, refinement, and resolution all transform together. Different slab roles (primary wave direction, secondary wave direction, or zero-gradient direction) need not produce the same error magnitude. Nor should the axis and tilted modes have the same error, as their `|k|` differs.

## Acceptance criteria

For each run, check the exact initial cell average (`max error <1e-12`), radiation positivity, relative total-radiation-energy drift `<1e-12`, committed coarse/fine face-flux mismatch normalized by `D A |k|` `<1e-11`, 12/12 converged Newton and FGMRES solves, and absence of an automatic tangential-reconstruction retry. The maximum difference of final Er after the appropriate full-cell rotation/reflection should be `<1e-12`. Second-order global convergence is assessed from N=32/64/128 against the BE reference, with the observed order reported rather than assumed.

## N=32 completed result

All **105/105** configurations completed and passed the numerical quality checks. The maximum initial cell-average mismatch was `2.22e-16`; minimum Er was `0.95045`; maximum relative total-Er drift was `1.08e-14`; maximum shared-face mismatch normalized by `D A |k|` was `3.02e-14`. Every run had 12/12 converged Newton/FGMRES solves; maximum Newton iterations per solve was 1, and the maximum reported FGMRES relative residual was `6.06e-11`. Across all exact rotated/reflected orbit pairs, the maximum final-Er difference was **`2.22e-16`**.

Representative L1 errors at finest N=64:

| Wave | Slab normal role | Uniform | SMR on | SMR off | off/on |
|---|---|---:|---:|---:|---:|
| axis x | wave direction | 1.875e-7 | 7.148e-7 | 7.148e-7 | 1.00 |
| axis x | zero-gradient direction | 1.875e-7 | 4.685e-7 | 7.265e-6 | 15.51 |
| tilted x+y | primary direction x | 2.069e-7 | 3.981e-6 | 6.607e-6 | 1.66 |
| tilted x+y | secondary direction y | 2.069e-7 | 1.093e-6 | 4.588e-6 | 4.20 |
| tilted x+y | zero-gradient direction z | 2.069e-7 | 6.203e-7 | 7.413e-6 | 11.95 |

For the tilted mode with slab normal z, the actual committed fine-subface area-mean `|F_z|/(D A |k|)` is `0.00553` with reconstruction and `0.16069` without it. The analytic normal flux is zero. A signed-net-flux comparison would hide cancellation among subfaces. On/off equality for the axis wave with wave-aligned slab normal is expected because no tangential gradient exists there.

The separate high-wavenumber `(7,4,0)` stress matrix also completed 105/105 N=32 cases with rotated final-field difference ≤`1.89e-15`, but its absolute spatial errors at N=32 are under-resolved. It is **not** mixed into the low-harmonic convergence study.

## Reproducibility and current running jobs

Local raw N=32 data: `/home/kosuke/simulation/wor216_rotation_low_runs_20261210/canonical/`. A subset was hardlinked from completed original runs after the first launcher was found to use ambiguous names that omitted box aspect ratio; the originals remain under `full/`, and the canonical copies carry `linked_from.txt`. This was a naming and archival problem, not a numerical-solver failure. The corrected launcher includes all three box lengths in the run name.

XD raw data: `/work/mizutaniks/wor216_rotation_20261210/low_runs/`, source and build logs under the same parent. N=64 full-matrix arrays `361804` (M-test-a) and `361805` (P-test-a); N=128 first full run `361814` and representative array `361815` (P-debug); N=64 MeshBlock cross-check `361825` (M-debug). The N=128 one-step pilot `361809` completed in 49 seconds with Slurm MaxRSS about 76 GB, and the first 12-step run `361814` completed in 417 seconds with MaxRSS about 77 GB. The first N=128 tilted x+y/normal-x L1 is `3.15264e-7`; the N=64 value is `1.20621e-6`, giving order `1.9358` between these resolutions. This is a partial convergence result pending the other slab roles.

The exact source commit/tree, input and binary SHA, compile flags, MPI rank count, and environment flags are stored in each run's `command.json` and `input.used`. Local O3/MPI/double binary SHA: `a494f6beec3ae212ee971984eda0c5ed45a69d4851d14ffb684b6152bc2f9647`; XD O3/MPI/double binary SHA: `1a62404e8932666a50f38e4ba31354ef4e9f72682184999748c98626e860f698` (GCC 8.5, Intel MPI 2021.13, HDF5-parallel 1.14.5). There are different binary SHAs because local and XD compiler/MPI environments differ; numerical rotation comparisons are made within a resolution and binary.

The reproducible scripts are `run_rotation.py`, `run_rotation_matrix.py`, `make_rotation_manifests.py`, `xd_rotation_build.sbatch`, `xd_rotation_matrix.sbatch`, `xd_rotation_batch.sbatch`, `analyze_rotation.py`, `compare_rotations.py`, `summarize_rotation.py`, `plot_rotation.py`, and `make_rotation_html.py` in this directory. CSV, PDF, PNG and the embedded-image offline HTML are under `rotation_results_20261210/`. The final HTML will show completion counts separately for N=32, N=64 and N=128. The earlier 45-degree WOR-216 results and publication figures remain separate and unchanged.

## Pending

1. Complete and verify the N=64 all-direction matrix and N=128 representative convergence cases.
2. Transfer XD raw outputs, run the same BE cell-average analysis, and check all permutation/reflection orbit maps.
3. Compute the complete observed convergence orders and update the PDF/PNG/HTML and WOR-216 final comment.
