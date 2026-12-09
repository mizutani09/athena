# WOR-228: extension of Gaussian fixed-q refinement

## Provenance and calculation

The new data use the fixed publication source
`54494e9ee31c8abf87e2a7b9429748516383dd5d` (`src` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`) and the previously
validated WOR-222 double-precision oneAPI `-O3` MPI/HDF5 binary SHA-256
`3d35f222a4074024211e5eb57990688aee700745edd5c9c057f0ded4fa7602f4`.
No production source, solver default, existing input, old output, Figure 2
candidate, or TeX was changed. All cases keep the Gaussian initial state,
analytic x boundary, fixed gas, fixed limiter `lambda=1/3`, cubic cells,
8³ MeshBlocks and Newton/FGMRES thresholds from WOR-222. The final code
time is `T=0.00781790848120669` and

`q=D₀ Δt/Δx²`, where `D₀=c/(3ρ κ_R)`.

The new job 360775 ran on one shared XD2000 node in P-debug, using four
ranks at `Nx=32` (four MeshBlocks) and eight ranks otherwise. It completed
in 1:04, exit 0. Its eleven new cases are:

| q | New Nx | Corresponding step counts | Reused Nx=512 source |
|--:|:--|:--|:--|
| 0.25 | 32, 64, 128, 256 | 20, 80, 320, 1280 | WOR-222 job 359820, 5120 steps |
| 1 | 32, 64, 128, 256 | 5, 20, 80, 320 | WOR-222 job 359771, 1280 steps |
| 2 | 64, 128, 256 | 10, 40, 160 | WOR-222 job 359771, 640 steps |

The earlier WOR-228 `q=0.5` five-resolution series is reused without
recalculation. Regenerating the three old `Nx=512` control inputs with the
unchanged generator gave **exactly** their original SHA-256 values. The new
input SHA-256 values are in `inputs/manifest.csv`.

At the common final time, `Nx=32,q=2` would require 2.5 equal timesteps.
This is why the strict `q=2` curve starts at `Nx=64`; a half-step at the end
would break its fixed-q definition. Every included case uses an integer
step count and has actual constant `dt` in the solver log; no hydro CFL cap
or fractional final step occurred.

## Accuracy

The table reports relative L1 errors against the analytic **point**
profile and a log-log fit over all available resolutions. The input PGen
samples the initial analytic point profile at cell centers. A second
analytic **cell-average** reference is stored in the CSV and shown in the
right panel of the figure.

| q | Nx range | Point L1 at coarsest Nx | Point L1 at Nx512 | Point fit order | Cell-average fit order |
|--:|:--|--:|--:|--:|--:|
| 0.25 | 32–512 | 3.66665e-3 | 1.44106e-5 | 1.9980 | 1.9973 |
| 0.5 (existing) | 32–512 | 5.76177e-3 | 2.30553e-5 | 1.9922 | 1.9943 |
| 1 | 32–512 | 9.74618e-3 | 4.03411e-5 | 1.9813 | 1.9846 |
| 2 | 64–512 | 4.64981e-3 | 7.48984e-5 | 1.9860 | 1.9875 |

At a common resolution, increasing `q` increases the error prefactor. All
four slopes are close to two. Since fixed `q` implies `Δt ∝ Δx²`, these
are **combined space-time refinement** results. They cannot alone establish
the pure spatial order or temporal order. The WOR-222/WOR-228 fixed-grid
time sweep provides the separate temporal comparison.

The `q=1,Nx=32` point uses only five steps, and the `q=2` fit has four
rather than five resolutions. The complete per-case error, pairwise order,
actual timestep, solver and provenance records are in
`results/fixedq_metrics.csv`.

## Numerical audit and reproducibility

The analysis script rejects a run unless all accepted Newton steps
converged below max norm `1e-11`, all recorded true FGMRES relative
residuals were below their configured targets, every linear exceptional
acceptance flag was zero, and both double-precision HDF profiles had the
expected grid and times. It also checks finite positive radiation energy,
input SHA and constant timestep. The new job's maximum Newton final max
norm was `3.61e-13`; its maximum true FGMRES relative residual was below
`1e-10`. No retry, backup or failure event was present. The smallest final
radiation energy across all combined runs was positive (`2208.28` in the
same analysis units). The largest Slurm step MaxRSS in the new job was
`1,222,608 KiB` (about `1.17 GiB`); this is a step measurement, not
allocated-node peak RSS.

- Comparison PDF: `figures/wor228_fixedq_comparison.pdf` (also PNG).
- Data: `results/fixedq_metrics.csv`, `fixedq_profiles.csv`, and
  `fixedq_summary.json`. The metrics include per-case input and HDF SHA-256.
- Reproduction: `make_inputs.py`, `fixedq_extension.sbatch`, `analyze.py`,
  `plot.py`, and exact local commands in `README.md`.
- Local new raw job:
  `/home/kosuke/simulation/wor228_gaussian_runs_20261209/fixedq_extension_job360775/`.
  XD original:
  `/work/mizutaniks/wor228_gaussian_20261209/fixedq_extension/output/fixedq_job360775/`.
  The local directory has Slurm accounting, job script, modules, per-case
  inputs, stdout/stderr, resource reports, HDF and a verified SHA manifest.
- Dropbox raw archive:
  `dropbox:raw_packages/wor228_gaussian_20261209/fixedq_extension_job360775.tar.gz`.
  Archive SHA-256 is
  `26bf375dcf233220d517379aab9ce17b62ff7e81d965cf06e886a796c902a89a`;
  Dropbox readback matched this digest.
- Dropbox analysis mirror:
  `dropbox:raw_packages/wor228_gaussian_20261209/fixedq_extension_analysis/`.
  The checksum check found 24 matching files and zero differences.

Suggested caption: *Combined space-time refinement of Gaussian radiation
diffusion at a common physical time. Relative L1 error against the analytic
point profile (left) and analytic cell-average profile (right) is shown
for fixed diffusion numbers `q=D₀Δt/Δx²` of 0.25, 0.5, 1 and 2. The
`q=2,Nx=32` point is absent because the common final time requires 2.5
equal steps. The dashed line indicates second-order scaling; the timestep
changes with resolution along each curve.*

**Adoption:** supplementary comparison candidate. The previously adopted
Figure and the earlier WOR-228 Figure 2 candidate are preserved. The author
and paper editor should decide whether to use this comparison as the main
left panel, a supplementary figure, or technical material.
