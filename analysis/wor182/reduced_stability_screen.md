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

1. Start directly at the CFL timestep when the first implicit solve converges
   cleanly.  The enlarged-core screens do not need the old 100-step
   `dt=1e-5` radiation ramp: their first CFL-limited steps converge in three
   Newton iterations.  Retain a capped-start comparison only when a new
   model, table, or coupling change fails this check.
2. Run the coarse model for at least three dynamical times.  Reject only a
   solver failure, a runaway, or a clear secular trend; do not reject bounded
   convection merely because Mach numbers grow from zero.
3. Repeat surviving changes on the medium mesh for at least three dynamical
   times.
4. Run the surviving nonrotating and rotating models for at least three
   undamped dynamical times on the production mesh before CE handoff.

The startup and restart wrappers record the repository path and binary,
input, profile, EOS, opacity and restart hashes together with the effective
FGMRES and timestep settings.  `WOR182_ATHENA_SHA256` can make a launch fail
before MPI startup if it points at a different build.  Independent run
directories are used for every comparison.  Restart input overlays are
opt-in because a generic input file can replace the reduced mesh dimensions
stored in a restart.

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
transient.

Coarse root-16 job `356550` reached `3 t_dyn` in 9 minutes 15 seconds on two
nodes.  It remained conservative (mass drift `-4.26e-6`, source-adjusted
energy drift `-1.69e-4 |W|`) and its final flow was noncoherent convection:
radial Mach RMS `0.0850`, radial kinetic energy `1.73e-3 |W|`, and coherent
radial kinetic energy only `0.047%` of the radial component.  Its late kinetic
energy was still increasing, so a fresh-start `6 t_dyn` replication is job
`356584`; the coarse mesh is a screen, not a final stability claim.

The otherwise identical luminous root-16 job `356554` also completed
`3 t_dyn` in 9 minutes 22 seconds.  Injecting `1.1631598e5 L_sun` raised the
final radial Mach RMS to `0.1046`, the radial kinetic energy to
`2.49e-3 |W|`, and the mean-radius drift to `2.70%`.  The flow remains highly
noncoherent (`0.017%` coherent radial fraction), but the final-one-dynamical-
time kinetic-energy slope is `+0.415/t_dyn`; job `356601` therefore extends it
to `6 t_dyn` before deciding whether this is convective saturation or secular
heating-driven expansion.  Medium root-32 nonluminous continuation job
`356602` supplies the resolution check.

Rotating root-32 nonluminous job `356552` completed `3 t_dyn` in 18 minutes
34 seconds.  It is the strongest reduced-mesh result so far: mass drift
`-3.41e-7`, source-adjusted energy drift `-1.81e-4 |W|`, angular-momentum
drift `0.119%`, radial Mach RMS `0.0427`, and mean-radius drift `0.458%`.
Radial kinetic energy was statistically flat over the final dynamical time
(`-0.0196/t_dyn`), while nonradial kinetic energy continued to grow.  The
coherent radial fraction was only `0.114%`, so this is consistent with
developing convection rather than a radial runaway.  Job `356603` extends it
to `6 t_dyn`.

## Restart rank-count failure

The first reduced-model continuation attempts failed during MPI startup, not
in the fluid or FLD solve.  A one-rank read proved the files were intact.
With 56 ranks, the invalid MPI tag was `-2047`, corresponding to a neighbor
local ID of `-1`.  Restart files preserve measured, heterogeneous MeshBlock
costs; the greedy load balancer could consume too many blocks on high ranks
when the block count was only slightly larger than the rank count, leaving
some ranks absent from `ranklist` and their `nslist` entries uninitialized.

Commit `9b741786e` forces the assignment to retain at least one MeshBlock for
every remaining rank and explicitly rejects an incomplete assignment.  Jobs
`356599` (56 ranks) and `356600` (112 ranks) both reloaded the same 120-block
checkpoint with collective MPI-IO and advanced two steps.  Independent
restart reads remain available as a diagnostic, but are not needed for this
failure.  Subsequent continuation jobs use `356600` as their short-queue
preflight and pin binary SHA-256
`6615c99853f5fb45c22dc87f795ecd47a54150d50daf435f97c4dec2a9a983b0`.
