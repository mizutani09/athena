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
an external control. New fixed-source `3/rk3`, `3c/rk2`, and `3c/rk3` short
pilots completed as XD job 360310 on the debug queue. Their full runs are
queued as job 360313 on P-large-a. The `3f` and `wenoz` paths passed a local
single-rank 20-step compile/run and will be rebuilt with the same XD toolchain
for full comparison. All experimental data are kept separate from the adopted
512³ pulse calculation and manuscript Figure 10.

The final comparison should report aligned static/moving density, gas
temperature, radiation energy and velocity; pulse-contrast-normalized scalar
errors; and

`Delta_v_over_vadv = ([v_moving(x + vadv*t) - vadv] - v_static(x))/vadv`,

with `vadv=10^6 cm/s`. Conservation, positivity, transverse uniformity,
Newton convergence, true FGMRES residual, retry/fallback events, and actual
timesteps are checked before including a case. The final figure will display
`Delta_v/vadv` with a zero reference line.
