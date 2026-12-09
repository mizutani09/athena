# WOR-228: Gaussian diffusion Figure 2 completion

This isolated branch adds five **verification calculations** to the fixed
publication source. The source commit is
`54494e9ee31c8abf87e2a7b9429748516383dd5d`; `git rev-parse HEAD:src` is
`62db17d416cd7f2e733b134d95f939a7c33746cf`. No production source,
solver default or paper TeX is changed. The original WOR-222 twelve-case
time sweep and existing Figure remain intact.

The common final code time is `0.00781790848120669`. All inputs use the
existing Gaussian PGen, `hydro/active=fixed`, fixed FLD limiter `lambda=1/3`,
analytic x ghost-cell boundaries, cubic cells and 8³ MeshBlocks. The input
generator is an unchanged copy of WOR-222's `wor222_make_input.py`. As a
control, regenerating the existing `Nx=512, q=0.5, 2560-step` input yielded
the exact original SHA-256
`30ba5bcd0f3ca5a72b5312d28286056ce8fc5796377f81f99edaa36f08f8d5a6`.
The existing XD binary from WOR-222 job 359771 is reused; its SHA-256 is
`3d35f222a4074024211e5eb57990688aee700745edd5c9c057f0ded4fa7602f4`.

| New case | Target q | Nx × Ny × Nz | Steps | MPI ranks | XD job |
|:--|--:|:--|--:|--:|--:|
| Temporal gap | 0.125 | 512 × 8 × 8 | 10240 | 8 | 360760 |
| Spatial series | 0.5 | 32 × 8 × 8 | 10 | 4 | 360761 |
| Spatial series | 0.5 | 64 × 8 × 8 | 40 | 8 | 360761 |
| Spatial series | 0.5 | 128 × 8 × 8 | 160 | 8 | 360761 |
| Spatial series | 0.5 | 256 × 8 × 8 | 640 | 8 | 360761 |
| Reused spatial endpoint | 0.5 | 512 × 8 × 8 | 2560 | 8 | WOR-222 job 359771 |

The choices give integer step counts at the same final time and nominally
exact `q=D₀Δt/Δx²`; there is no planned fractional last step. The actual
per-step dt and final HDF time must still pass audit. The `Nx=32` case has
only four MeshBlocks, so it uses four ranks within the eight-task allocation.
The different rank count is recorded; these are accuracy, not timing, data.

XD raw root: `/work/mizutaniks/wor228_gaussian_20261209/`.
Inputs and the two P-debug job scripts are under this directory. Once both
jobs finish, `prepare_temporal_manifest.py` will create a new read-only view
of the old twelve cases plus q=0.125. `wor222_analyze.py` then regenerates
the thirteen-point time-reference metrics. `analyze_spatial.py` audits the
five-resolution fixed-q series. `plot_figure2_candidate.py` produces a
paper-style two-panel PDF from the **new** CSVs. These analyses do not alter
the old raw data or Figure.

Both jobs completed successfully; measured results and interpretation are in
`RESULTS.md`. To reproduce the analysis from the preserved local raw data,
run the following from this directory. Use a fresh directory for the
13-case symlink view because its generator refuses to overwrite prior work.

```bash
python3 prepare_temporal_manifest.py \
  /home/kosuke/simulation/wor221_226_runs_20261209/wor222_all12_manifest_job359833 \
  /home/kosuke/simulation/wor228_gaussian_runs_20261209/q0125_job360760/case_nx512_q0p125 \
  /home/kosuke/simulation/wor228_gaussian_runs_20261209/temporal13_view_new
python3 wor222_analyze.py \
  /home/kosuke/simulation/wor228_gaussian_runs_20261209/temporal13_view_new \
  results_temporal13_new
python3 analyze_spatial.py \
  /home/kosuke/simulation/wor228_gaussian_runs_20261209/spatial_q05_job360761 \
  /home/kosuke/simulation/wor221_226_runs_20261209/wor222_sweep_job359771/case_q0p5 \
  /home/kosuke/simulation/wor221_226_runs_20261209/wor222_sweep_job359771/case_q0p5/input.used \
  results_spatial_new
python3 plot_figure2_candidate.py \
  results_spatial_new/spatial_metrics.csv \
  results_temporal13_new/wor222_error_metrics.csv \
  figures_new
```
