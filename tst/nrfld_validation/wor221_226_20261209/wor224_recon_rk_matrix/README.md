# WOR-224: radiation-pulse reconstruction × RK matrix

This is an isolated verification branch for the collaborator-requested matrix:
`xorder={3,3f,3c,wenoz}` × `integrator={rk2,rk3}`. Each point requires a static
and a moving-frame run, so the complete matrix contains 16 physical runs.
All inputs retain the original 128 × 8 × 8 cubic-cell pulse conditions,
periodic boundaries, `cfl_number=0.03`, the same physical end time
`tlim=906.75278`, and the existing native FLD solver settings. Every case
records the actual number and sequence of timesteps, because CFL-selected
timesteps need not be identical across variants.

The publication source baseline is commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, with `src` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`. This branch ports only
explicit reconstruction choices from Athena++ `origin/master` commit
`053bc738d5c85dac717326b4338b34c7db4e715d` into the fixed FLD source.
`3` and `3c` use the unmodified publication PPM paths. `3f` uses the
main-branch fast PPM; `wenoz` uses its primitive-variable WENO-Z. Both new
choices are dispatched through the existing PPM calls for hydro and the FLD
face-state variables. No implicit FLD algorithm or default was changed.
The main-branch scalar WENO-Z loop used `n<nu` with `nu=GetDim4()-1`, which
would omit the last scalar component. This isolated overlay uses `n<=nu`
consistently with the existing scalar PPM implementation, so all FLD face
components are reconstructed. This correction is part of the experimental
overlay, not an upstream or production change.

The FLD code performs its implicit solve **once after all explicit RK stages**
(`src/main.cpp`), so switching from RK2 to RK3 changes the explicit transport
integrator but does not make the overall split FLD method third-order in time.
The comparison tests the coupled end result and must not be advertised as a
global third-order convergence demonstration.

The prior fixed-source `3/rk2` static/moving pair in job 359835 is retained as
an external control. Fixed-source `3/rk3`, `3c/rk2`, and `3c/rk3` short
pilots completed as XD job 360310. The isolated overlay pilot completed as XD
job 360323, covering `3f` and `wenoz` with both RK choices and both frames,
plus a `3/rk2` static control. All 15 XD pilot cases reached 20 accepted
steps, retained positive thermodynamic fields and exact transverse symmetry,
and conserved integrated mass and total energy to roundoff. The largest
accepted Newton max residual was `2.39e-11`; the largest true FGMRES relative
residual was `9.30e-9` against the `1e-8` target. Static cases used one
backward retry at the first step; all moving cases used none. Rank-local
diagnostic text can interrupt a failed Newton line in MPI stdout, so the
matrix analyzer pairs retry events with the separate clean accepted records.

The first same-source full comparison job 360325 was allocated only **one** CPU
despite requesting eight MPI ranks (Slurm `ReqCPUS=8`, `AllocCPUS=1`). It
advanced only about 202 of the roughly 7,158 steps of the first case in 90
minutes; it was canceled, and its partial record remains at the original XD
path. It is not an accuracy or solver result. Replacement XD job 360355 uses
an explicit `--ntasks-per-node=8` request and checks the allocated CPU count
before running the 16-case matrix. Slurm confirmed `ReqCPUS=AllocCPUS=8`.
The first dependent analysis job 360392 exposed MPI-interleaved stdout that
the parser missed. Corrected analysis job 360655 completed successfully and
wrote CSV and paper-style PDFs under
`/work/mizutaniks/wor224_recon_rk_matrix_20261209/analysis/full_overlay_job360355/`.
The separate fixed-source full job 360313
was canceled while pending because it would duplicate the `3`/`3c` cases
within the same-source matrix. The overlay binary SHA-256 is
`32df02c482babb21753062f249dfce465e933a119594f3fa10d8425291177949`;
it was built with `mpicxx -O3 -std=c++11 -O3`, MPI, double HDF5, three ghost
cells, and the native FLD solver. The source archive SHA-256 is
`be82a67e4376e1e9edd87c62be13a2705e6f64d5d935b9719dcffb07ea1505be`.
All 16 full runs completed as job 360355; the numerical audit, figures,
tables, raw paths and manuscript adoption guidance are in `RESULTS.md` and
`results_full/`. All experimental data remain separate from the adopted 512³
pulse calculation and manuscript Figure 10.

The final comparison reports aligned static/moving density, gas
temperature, radiation energy and velocity; pulse-contrast-normalized scalar
errors; and

`Delta_v_over_vadv = ([v_moving(x + vadv*t) - vadv] - v_static(x))/vadv`,

with `vadv=10^6 cm/s`. Conservation, positivity, transverse uniformity,
Newton convergence, true FGMRES residual, retry/fallback events, and actual
timesteps are checked before including a case. The final figure displays
`Delta_v/vadv` with a zero reference line.
