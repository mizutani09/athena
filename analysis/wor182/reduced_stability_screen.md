# Reduced stability screens

The production stability decision still requires at least three undamped
dynamical times at the intended mesh.  A short run with small velocity is not
an acceptance test.  Reduced meshes are used only to reject poor model or
solver choices quickly before spending production-node hours.

For this star, one dynamical time is `470.06031` code units.  Stability means
bounded, statistically stationary convection rather than velocity decay to
zero.  The relevant checks are:

- no hydrodynamic or implicit-solver failure;
- no secular contraction, expansion, mass loss, or energy drift;
- bounded kinetic energy and Mach-number distributions over the final
  dynamical time;
- no growing coherent radial pulsation, distinguished from noncoherent
  convective motion.

## Mesh ladder

All stages retain the same tabulated material EOS, opacity, FLD coupling,
mixed-frame terms, fourth-order `4wz` hydrodynamics, mapped profile, and
softened-core physics.  Only the mesh is changed.

| stage | root cells | surface AMR | finest cell | core-radius cells | use |
|---|---:|---:|---:|---:|---|
| coarse screen | 16 | L1 | 18.75 R_sun | 3.5 | reject grossly unstable choices |
| medium screen | 32 | L1 | 9.375 R_sun | 6.9 | repeat promising choices and estimate resolution sensitivity |
| production | 64 | L2 | 4.6875 R_sun | 13.9 | final multi-dynamical-time decision |

The surface cell widths in the coarse and medium screens are respectively
`75` and `37.5 R_sun`, compared with `9.375 R_sun` in production.  They
therefore cannot validate photospheric transport or surface convection.  A
candidate that survives a reduced screen must still be rerun with the
production surface refinement.

The medium initial mesh in job `356528` has 176 MeshBlocks, versus 3744 near
the end of the production-resolution nonrotating run `355866`, a factor of
21.3 fewer.  It retains a CFL-limited step near `0.515` at CFL 0.3.  Its
measured throughput is suitable for approximately two dynamical times per
one-node 30-minute allocation after the reusable radiation-startup checkpoint
has been constructed.

## Execution protocol

1. Build the radiation-startup checkpoint once, retaining the conservative
   `dt=1e-5` cap through code time `1e-3` and writing restart files every 50
   cycles.
2. Run the coarse model for at least three dynamical times.  Reject only a
   solver failure, a runaway, or a clear secular trend; do not reject bounded
   convection merely because Mach numbers grow from zero.
3. Repeat surviving changes on the medium mesh for at least three dynamical
   times.
4. Run the surviving nonrotating and rotating models for at least three
   undamped dynamical times on the production mesh before CE handoff.

The startup and restart wrappers record the binary, input, profile, EOS,
opacity and restart hashes together with the effective FGMRES and timestep
settings.  Independent run directories are used for every comparison.

## Enlarged-core result

BSCF branch `wor182-coarse-core-screen-20261205` at commit `521b658`
provides an independent 8.0066-Msun cut model with a 128.88-Rsun support
radius.  Its gas mass differs from the 7.00-Msun model by `-0.334%` and its
binding energy by about `-5.8%`; this is an explicit outer-envelope-focused
model systematic, not a silent softening change.

Root-32 job `356548` tested the enlarged-core nonrotating profile without the
100-step radiation timestep ramp.  The first step used `dt=0.681` and the
implicit solve converged in three Newton iterations with at most nine FGMRES
iterations.  It reached `1.0248 t_dyn` in about 15 minutes on one shared
M-debug node.  At the endpoint:

- mass drift was `-3.49e-7`;
- source-adjusted energy drift was `-9.86e-5 |W|`;
- radial Mach RMS was `0.0230`;
- coherent radial kinetic energy was only `0.239%` of radial kinetic energy;
- mean-radius drift was `0.396%`;
- full and core-region force residuals were `0.00465` and `0.00484`.

The kinetic energies were still growing, so this one-dynamical-time result is
only a preflight.  At equal code time near 329, however, the enlarged-core
model had radial Mach RMS `0.0194` instead of `0.0485` and about one tenth the
radial kinetic energy of the original-core root-32 job `356528`.  This points
to resolved core force balance as a critical contributor to the original
transient.  Job `356550` is the three-dynamical-time coarse follow-up.
