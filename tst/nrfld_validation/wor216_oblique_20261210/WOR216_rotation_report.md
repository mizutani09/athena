# WOR-216: 15-direction fixed-SMR diffusion rotation study

Status: **Final matrix complete and analysed: N=32 105/105, N=64 105/105, N=128 15/15 representative cases.** All 225 runs passed the numerical quality gate. This is an additional verification result for author review; no adopted paper figure has been replaced.

## Purpose and scope

The earlier WOR-216 45-degree oblique mode has equal x and y components. This independent follow-up uses a non-symmetric near-30-degree Fourier mode, rotates both the wave and the fixed slab normal among x, y and z, and compares uniform, SMR with tangential reconstruction, and SMR without tangential reconstruction. Production solver arithmetic, defaults, the publication TeX, and adopted figures are unchanged.

The verification-only source branch derives from publication commit `54494e9ee31c8abf87e2a7b9429748516383dd5d` (src tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). It adds signed integer Fourier modes and rectangular periodic boxes to the WOR-216 problem generator and read-only coarse/fine subface flux output to `src/nr_multigrid/NRFLD.cpp`. Verification source commit `d9331f38614f123f88246ac4919e6206c7170ecb`, src tree `5845c84a1ec42680a3df930ef2ad202994a5846b`. Later commits affect only scripts, data, and documentation.

## Geometry and reference

On a periodic box with lengths `L=(1,1.75,1)`, a fundamental Fourier mode `n=(1,±1,0)` has physical wavevector `k_i=2πn_i/L_i` and angle `atan(4/7)=29.744881°` from its primary axis. The box and wavevector are permuted over all coordinate axes. This gives the three axis controls and twelve signed tilted orientations agreed with the author. Exact 30 degrees would require an irrational box aspect ratio and cannot be represented with periodic, cubic cells and integer cell counts. The normal-axis SMR slab occupies `[0.25 L_normal,0.75 L_normal]` and spans the other two directions. Each orientation has one uniform-fine control and six SMR configurations (normal x/y/z × reconstruction on/off), thus 105 configurations per full resolution.

The root grid has N=32/64/128 cubic cells per unit length, i.e. `(N,1.75N,N)` for the reference tilted orientation. The uniform control has half the cell width everywhere; the SMR slab has one additional level. MeshBlocks are 8³ for N≤64 and 16³ for N=128. A same-resolution N=64 x+y/normal-x test with 8³ versus 16³ blocks produced **exactly the same final Er field** (`max |ΔEr|=0.0` on all finest-grid leaves). The initial radiation-energy cell average is exactly

`Er_bar = 1 + A [Π_i sinc(π n_i Δx_i/L_i)] cos(2π Σ_i n_i x_i/L_i)`, with `A=0.05` and background `E0=1`.

Constant opacity `κ=4`, fixed limiter `λ=1/3`, constant density, radiation-only diffusion, periodic boundaries, and no radiation force, thermal coupling, mixed-frame terms, or imposed gas motion are used. All full runs use 12 fixed steps `Δt=0.00025` to `t=0.003`. The native Newton–FGMRES+MG solver uses nonlinear and linear thresholds `1e-10`; tangential automatic retry is disabled. The main reference is the analytic backward-Euler cell average with the *measured* timestep sequence: `A_{j+1}=A_j/(1+D|k|²Δt_j)`, `D=0.06245676208333333`. The global absolute L1 and L2 errors are leaf-volume weighted. Coarse, fine, and interface-band errors are archived separately.

The test is a decaying diffusion eigenmode, not a propagating wave with an oscillation period. Its e-folding time `τ_mode=1/(D|k|²)` is `0.405565` for an axis mode and `0.305734` for the near-30-degree tilted mode. Thus `t=0.003` spans only `0.7397%` and `0.9812%` of their respective mode times; the BE reference amplitude falls by `0.7368%` and `0.9761%`. From `leng_unit=4e10` and `sqrt(egas_unit/rho_unit)=1e7`, one code time unit is 4000 s, so the specified step and end time correspond to 1 s and 12 s. The cell-width diffusion time `τ_cell=Δx²/D` at the finest spacing is `0.003909`, `0.000977`, `0.000244` for root N=32/64/128; the corresponding per-step diffusion numbers `DΔt/Δx²` are `0.064`, `0.256`, `1.023`. These local cell scales can be comparable to the run duration even though the global Fourier amplitude barely changes. The length-one light-crossing time is `0.000334`, but this diffusion verification does not model a propagating radiation front. Gas dynamical and thermal-exchange times are not active in this setup.

The reference is independent of the computed field: for `∂t Er=D∇²Er`, `cos(k·x)` is a Laplacian eigenfunction with eigenvalue `−|k|²`. Multiply its amplitude once per *recorded* time increment by `(1+D|k|²Δt)⁻¹`, then analytically average over each leaf cell using the product `Π_i sinc(k_i Δx_i/2)`. This matches the time discretization and the cell-average meaning of the HDF values while retaining the continuous spatial Fourier mode as the reference; it is not a fully converged discrete-grid solution.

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

## Final rotation, convergence, and reconstruction result

All 225 analysed runs passed: exact initial cell-average mismatch at most `2.22e-16`, minimum `Er=0.9503733`, maximum relative total-Er drift `2.343e-14`, maximum shared coarse/fine face-flux mismatch divided by `D A |k|` `1.207e-13`, and 12/12 converged Newton and FGMRES solves per run. The maximum Newton iteration count was one and maximum true FGMRES relative residual `9.962e-11` under the specified `1e-10` tolerance. No automatic tangential fallback occurred. Two run directories with `_retry1` suffix were successful reruns after incomplete launcher output was preserved; no failed physics run was included.

The 15 orientation matrix is complete at root N=32 and 64. Every corresponding coordinate-permutation/reflection orbit agrees after rotating the full final leaf field: maximum pointwise difference **`2.22e-16`**, including the sampled N=128 x–y to y–z rotated pair. This is a symmetry check for *equivalent* wave, box, and slab configurations, not a claim that distinct slab roles have equal errors.

The measured global L1 orders relative to the analytic BE cell-average reference are:

| Mode / slab role | Grid | root 32→64 | root 64→128 |
|---|---|---:|---:|
| axis / wave-normal | SMR on or off | 1.987 | 1.996 |
| axis / inactive-normal | SMR on | 1.999 | 2.000 |
| axis / inactive-normal | SMR off | 1.798 | 1.685 |
| tilted / primary-normal | SMR on | 1.723 | 1.936 |
| tilted / primary-normal | SMR off | 1.774 | 1.901 |
| tilted / secondary-normal | SMR on | 1.792 | 1.960 |
| tilted / secondary-normal | SMR off | 1.879 | 1.732 |
| tilted / inactive-normal | SMR on | 2.129 | 2.066 |
| tilted / inactive-normal | SMR off | 1.747 | 1.610 |
| axis / tilted | uniform | 2.000 / 1.999 | 2.000 / 2.000 |

At root N=64 (finest cell width 1/128), SMR off/on L1 ratios were exactly 1.00 for an axis wave with a wave-normal slab, 17.82 for the axis inactive-normal slab, and 1.60, 3.95, 15.57 for tilted primary-, secondary-, inactive-normal slabs. Across all rotated members of each role, these ratios varied only at floating-point roundoff. The tilted primary-normal case had `L1_on=1.206211e-6` and `L1_off=1.931558e-6`; its interface band occupied 12.5% of the domain volume and contributed `1.030479e-6` and `1.751503e-6` to the respective global L1. The band contracts with resolution, so its separate trend is not a global spatial order.

For the tilted zero-analytic-normal-flux control at root N=32, area-mean committed fine-subface `|F_n|/(D A |k|)` was `0.00553` with reconstruction versus `0.16069` without. The on result decreases with resolution while the off result stays near `0.16`. The N=32 per-subface data include sign and position; this avoids cancellation in an interface-wide signed net flux. This diagnosis is distinct from shared-face conservation: the latter remains at roundoff for on and off, even when the off operator transports radiation spuriously across an analytically zero-flux normal.

The on scheme is near second order at the finer pair for all representative slab roles, while the coarsest tilted primary and secondary cases have measured orders below two. The off scheme is conservative but shows larger error and subquadratic convergence for tangential-gradient roles. The result supports the fixed-SMR constant-coefficient test and the utility of the present tangential reconstruction. It does **not** establish second-order convergence for variable opacity, nonlinear limiter, moving AMR, or every orientation individually at root N=128; those are outside this experiment.

## Reproducibility and completed jobs

Local raw N=32 data: `/home/kosuke/simulation/wor216_rotation_low_runs_20261210/canonical/`. A subset was hardlinked from completed original runs after the first launcher was found to use ambiguous names that omitted box aspect ratio; the originals remain under `full/`, and the canonical copies carry `linked_from.txt`. This was a naming and archival problem, not a numerical-solver failure. The corrected launcher includes all three box lengths in the run name.

XD raw data: `/work/mizutaniks/wor216_rotation_20261210/low_runs/`, source and build logs under the same parent. Compressed XD archives were copied and extracted under `/home/kosuke/simulation/wor216_rotation_low_runs_20261210/xd_archived_runs/`. Original N=64 arrays `361804` (M-test-a) and `361805` (P-test-a), N=128 first full run `361814` and representative array `361815` (P-debug), and N=64 MeshBlock cross-check `361825` (M-debug) were used. Pending array tasks were re-routed to completed batches `361937`, `361938` (M-debug), `361941` (M-test-a), `361942`, `361943` (P-debug), `361944` (P-test-a); scheduling cancellations and job status are recorded in `rotation_results_20261210/slurm_jobs.psv`. The N=128 one-step pilot `361809` completed in 49 seconds with Slurm MaxRSS about 76 GB, and the first 12-step run `361814` completed in 417 seconds with MaxRSS about 77 GB. For the tilted primary-normal example, `L1=1.20621e-6` at root N=64 and `3.15264e-7` at N=128 (order 1.9358).

The exact source commit/tree, input and binary SHA, compile flags, MPI rank count, and environment flags are stored in each run's `command.json` and `input.used`. Local O3/MPI/double binary SHA: `a494f6beec3ae212ee971984eda0c5ed45a69d4851d14ffb684b6152bc2f9647`; XD O3/MPI/double binary SHA: `1a62404e8932666a50f38e4ba31354ef4e9f72682184999748c98626e860f698` (GCC 8.5, Intel MPI 2021.13, HDF5-parallel 1.14.5). There are different binary SHAs because local and XD compiler/MPI environments differ; numerical rotation comparisons are made within a resolution and binary.

The reproducible scripts are `run_rotation.py`, `run_rotation_matrix.py`, `make_rotation_manifests.py`, `xd_rotation_build.sbatch`, `xd_rotation_matrix.sbatch`, `xd_rotation_batch.sbatch`, `archive_xd_runs.sh`, `collect_rotation_archives.sh`, `finalize_rotation.py`, `analyze_rotation.py`, `compare_rotations.py`, `summarize_rotation.py`, `plot_rotation.py`, and `make_rotation_html.py` in this directory. Final CSV, PDF, PNG, and self-contained offline HTML are under `rotation_results_20261210/`. Primary entry point: `rotation_results_20261210/wor216_rotation_overview.html`; one-row-per-run values: `summary.csv` and `quality_gate.csv`; observed orders: `convergence_orders.csv`; full orbit comparisons: `orbit_summary.csv` and `rotation_pairs.csv`; per-subface flux at root N=32: `subface_flux.csv.gz`. The earlier 45-degree WOR-216 results and publication figures remain separate and unchanged.

Author decision remaining: whether to use this additional fixed-SMR orientation study in Section 3.5 or retain the original normal-mode result and cite the new test only in discussion or supplement. No production-source or TeX merge is proposed here.
