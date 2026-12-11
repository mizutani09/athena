# WOR-224: radiation-pulse data handoff for the paper-writing session

Date: 2026-12-11. This file organizes completed numerical results. The manuscript TeX, figures, and production solver defaults have not been edited here. The author canceled the optional 512³ run and high-velocity sweep; the adopted comparison candidate is the completed 512×8×8 static/moving matrix.

## What the paper session should use

The authoritative numeric inputs are under `results512x8x8/` in this directory:

| File | Purpose |
|---|---|
| `wor224_512x8x8_profiles.csv` | 512 x-cell centers for each of four methods: static, periodically aligned moving, and signed moving-minus-static profiles for density, gas temperature, and radiation energy. This is the primary input to new spatial figures. |
| `wor224_512x8x8_metrics.csv` | Pulse-contrast relative L1 values (fractions, multiply by 100 for percent), pointwise temperature percent differences, conservation drifts, and cycle counts. |
| `wor224_512x8x8_summary.json` | Per-run final time, job/stage IDs, HDF SHA-256, binary SHA-256, convergence records, velocity mismatch, conservation, positivity-related checks, provenance. |
| `wor224_128_512_comparison.csv` | Four methods × two x resolutions, density/temperature/radiation pulse-contrast L1. The 128-grid data use a separate binary built from the same source tree. |
| `wor224_512x8x8_spatial.pdf` and `.png` | Diagnostic, full-domain, four-method spatial reference plot. Do not treat as already adopted manuscript art. |
| `wor224_128_512_comparison.pdf` and `.png` | Diagnostic 128/512 comparison plot. |

In the profile CSV, `x_cm` is the x-cell center in cm; `rho_*` is in g cm^-3, `Tgas_*` is in K, and `Erad_*` is in erg cm^-3. Each `*_difference` column is aligned moving minus static, in the field's physical units. There are 512 x positions for each method. For a pointwise relative-difference panel, calculate `100 * Q_difference / Q_static` from these columns; no new simulation or alignment step is needed.

Exact inputs are `inputs512x8x8/{static,v1_moving}_{plm,ppm3f,wenoz,wenomz}.input`. Reproduction/validation scripts are `analyze_512x8x8.py` and `compare_128_512.py`. The detailed run report is `WOR224_512X8X8_RESULTS_20261211.md`; the source audit and remaining method limits are in `AUDIT.md`. Raw HDF5 and logs are at `/home/kosuke/simulation/wor224_integration_runs_20261210/run512x8x8_xd/`; the full restart archive is on XD under `/work/mizutaniks/wor224_wenomz_release_20261210/run512x8x8/`.

## Physical and numerical conditions for a caption or Methods sentence

- Radiation pulse PGen of Krumholz et al. (2007) / Zhang et al. (2011). Initial local gas-radiation equilibrium: `T0=1e7 K`, `T1=2e7 K`, Gaussian width `w=24 cm`, background `rho0=1.2 g cm^-3`, `mu=2.33`, `gamma=5/3`; density chosen for constant initial gas-plus-radiation pressure. Planck and Rosseland mass opacities are `100 cm^2 g^-1`; fixed diffusion-limit limiter `lambda=1/3`.
- Cartesian periodic domain: x∈[-512,512] cm (512 cells), y,z∈[-8,8] cm (8 cells each), so `dx=dy=dz=2 cm`. MeshBlocks are 8³. The pulse depends on x only; this is a quasi-one-dimensional test in a 3D code, not a general 3D pulse test.
- Static versus a uniform x-velocity `v0=1e6 cm s^-1`. RK2, CFL 0.03, same physical input and solver settings for all four reconstructions. The only intentional differences across methods are `time/xorder` and the static/moving velocity. FGMRES with MG preconditioning, Newton target `1e-8`, linear input threshold `1e-10`, abort failure policy. The accepted true linear relative residual in the run logs is <`1e-8` for every solve; do not describe the input threshold as the achieved true residual target without distinguishing these quantities.
- Code end time `906.75278`, physical time `4.800561727097089e-5 s`. Shift moving profiles back by the prescribed `v0*t=48.00561727097089 cm` with periodic linear interpolation; no fitted shift or amplitude scaling. The profile CSV already contains the aligned moving values. The 512 grid has 2 cm x cells, hence the shift is not an integer number of cells. The measured difference includes the interpolation contribution.
- Executed source commit `ab8b4fb244f2aa253872b7ded6ec707f6ab9d46e`, `src/` tree `496ec9e92483946e26b319bac72d81449b4a1792`; XD binary SHA-256 `fef2d02bcd17d0e59e9ff11ca7bea0c3128b22901e39a759b8644234cdbc98c9`. The source audit branch adds validation files and leaves that `src/` tree unchanged. This is a WENO-MZ integration candidate, not the frozen paper source `54494e9ee31c8abf87e2a7b9429748516383dd5d` (`src/` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). The 128-grid candidate uses the same source tree but binary SHA-256 `57d98208862be901df423def04924e0a8477d391d236d3c5e42e3ffe88b541d5`.

## Numbers to report

The following percentages are static-versus-aligned-moving frame differences at the common final time. For field `Q`, the pulse-contrast L1 is `sum_x |Q_moving,aligned - Q_static| / sum_x |Q_static - Q_background|`. The denominator is the same method's *final static* profile. The pointwise temperature percent uses `100 |T_moving,aligned - T_static| / T_static` at each x center. The spatial diagnostic plot scales signed differences by the *common initial PLM pulse amplitude* per field, which is a third normalization.

| Reconstruction | Density L1 (%) | Gas T L1 (%) | Radiation E L1 (%) | Mean pointwise |T difference| (%) | Max pointwise |T difference| (%) | Max velocity mismatch (km/s) |
|---|---:|---:|---:|---:|---:|---:|
| PLM | 0.0158402 | 0.0104370 | 0.0105894 | 0.000614294 | 0.00230368 | 0.00655668 |
| PPM (3f) | 0.00246907 | 0.000975041 | 0.000747563 | 0.0000626999 | 0.000672015 | 0.00300019 |
| WENO-Z | 0.000527686 | 0.000345020 | 0.000319194 | 0.0000212267 | 0.000100406 | 0.000437886 |
| WENO-MZ | 0.000567503 | 0.000360499 | 0.000329987 | 0.0000222766 | 0.000111027 | 0.000485486 |

The four gas-temperature pulse-contrast L1 values at 128×8×8, in the same method order, are 0.135283%, 0.0250150%, 0.0305389%, and 0.00951727%. The 128→512 decreases are from combined grid/time-step refinement; the x cell widths are 8 and 2 cm, and the CFL time step changes. The transverse box changes from [-32,32] cm to [-8,8] cm so cells remain cubic. The pulse initial condition is independent of y and z. These results do not measure a pure spatial convergence order.

WENO-MZ's gas-temperature frame difference at 512 is ~29 times smaller than PLM's. WENO-Z is ~4.3% lower than WENO-MZ at 512 in this metric, while WENO-MZ was lowest at 128. Describe these two methods as close at 512; do not claim an invariant ranking or that frame consistency alone proves absolute solution accuracy. All eight runs reached the same time. Sixteen Slurm stages completed, with no exceptional solver acceptance. Maximum absolute relative mass and total-energy drifts across runs were `3.79e-14` and `1.87e-14`.

## Manuscript consistency check

At the time this handoff was prepared, the checked-out paper file `sample701.tex`, subsection **Advection of a Radiation Pulse**, still described a `512×4×4` grid and old one-method pulse-contrast values `0.01266%`, `0.006734%`, `0.005516%`, plus a maximum velocity mismatch `0.007102 km/s`. Its caption also says `512×4×4`. If the author chooses these new results, update the mesh description/caption to `512×8×8`, state which reconstruction is displayed, and replace those old values with the selected method's row above. Keep the manuscript's existing distinction between spatial profiles and pointwise signed relative difference: its right-hand quantity is `100(Q_moving,aligned-Q_static)/Q_static`, not the pulse-contrast L1 and not the diagnostic figure's initial-amplitude normalization. Use the primary profile CSV to draw that manuscript right-hand panel rather than copying a differently normalized diagnostic panel.

The existing `figs/wor107/replot.py` in the paper worktree supplies the manuscript plot style. The numerical branch plotting scripts import its style helpers without editing it. Figure layout, caption wording, and whether to show all four methods are for the paper-writing session and authors to decide. This handoff is data only.
