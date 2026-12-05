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
energy was still increasing, so fresh-start job `356584` extended the same
case to `6 t_dyn`.  It completed in 18 minutes 18 seconds with mass drift
`-6.61e-6` and source-adjusted energy drift `-2.18e-4 |W|`.  Over its final
dynamical time the radial kinetic energy was flat (`-0.0071/t_dyn`) and total
perturbation kinetic energy grew only `+0.042/t_dyn`; the coherent radial
fraction fell to `0.0038%`.  Nonradial kinetic energy and mean radius still
change slowly, so job `356604` extended the screen to `10 t_dyn`.  In the
final dynamical time its Mach RMS slope was `-0.0019/t_dyn`, total kinetic-
energy slope `+0.021/t_dyn`, nonradial kinetic-energy slope `-0.039/t_dyn`,
mean-radius slope `+0.0024/t_dyn`, and coherent radial fraction `0.025%`.
This is statistically stationary, bounded convection on the coarse mesh.
It remains a screening result rather than a photospheric validation.

The otherwise identical luminous root-16 job `356554` also completed
`3 t_dyn` in 9 minutes 22 seconds.  Injecting `1.1631598e5 L_sun` raised the
final radial Mach RMS to `0.1046`, the radial kinetic energy to
`2.49e-3 |W|`, and the mean-radius drift to `2.70%`.  The flow remains highly
noncoherent (`0.017%` coherent radial fraction), but the final-one-dynamical-
time kinetic-energy slope is `+0.415/t_dyn`; job `356601` therefore extends it
to `6 t_dyn` before deciding whether this is convective saturation or secular
heating-driven expansion.  Medium root-32 nonluminous continuation job
`356602` supplies the resolution check.

That root-32 nonrotating run reached `3 t_dyn` with radial Mach RMS `0.0320`,
radial kinetic energy `2.85e-4 |W|`, coherent radial fraction `1.5e-6`, and
only `0.050%` additional mean-radius drift from `1` to `3 t_dyn`.  Its radial
kinetic energy is about one sixth of the root-16 value, confirming that coarse
resolution amplifies the transient.  Job `356610` extended this promising
medium mesh to `6 t_dyn`.  It remained low amplitude (Mach RMS `0.0407`, total
kinetic energy `4.44e-4 |W|`, coherent radial fraction `0.012%`, mass drift
`-1.24e-6`), but its nonradial convection was still growing slowly.  Job
`356616` extends it to `10 t_dyn` to measure saturation.

At `6 t_dyn`, the luminous nonrotating case remained numerically robust but
had not become stationary: radial Mach RMS was `0.186`, total perturbation
kinetic energy grew `+0.121/t_dyn`, and mean radius grew `+0.0172/t_dyn` over
the final dynamical time.  The coherent radial fraction was only `0.188%`, so
this is not a coherent radial instability; it may be the envelope response to
continuous `1.1631598e5 L_sun` injection.  Job `356608` extended it to
`10 t_dyn`.  Over the final dynamical time Mach RMS, radial, nonradial and
total kinetic energy all declined, while the mean-radius slope fell to
`+0.0013/t_dyn`; the heated coarse model therefore also saturates rather than
running away.  Its local Mach numbers remain larger than desirable, so job
`356612` repeats the luminous nonrotating case on the root-32 mesh.

Rotating root-32 nonluminous job `356552` completed `3 t_dyn` in 18 minutes
34 seconds.  It is the strongest reduced-mesh result so far: mass drift
`-3.41e-7`, source-adjusted energy drift `-1.81e-4 |W|`, angular-momentum
drift `0.119%`, radial Mach RMS `0.0427`, and mean-radius drift `0.458%`.
Radial kinetic energy was statistically flat over the final dynamical time
(`-0.0196/t_dyn`), while nonradial kinetic energy continued to grow.  The
coherent radial fraction was only `0.114%`, so this is consistent with
developing convection rather than a radial runaway.  Job `356603` extended it
to `6 t_dyn`.  Over the final dynamical time, Mach RMS decreased
`-0.048/t_dyn`, total kinetic energy decreased `-0.0226/t_dyn`, nonradial
kinetic energy changed only `+0.0095/t_dyn`, and mean radius changed
`+1.7e-4/t_dyn`.  The coherent radial fraction was `0.043%`.  This is bounded,
statistically stationary convection in the rotating root-32 FLD model.

The corresponding rotating luminous job `356555` completed `3 t_dyn` with
mass drift `-4.40e-7`, angular-momentum drift `0.108%`, source-adjusted energy
drift `-1.94e-4 |W|`, radial Mach RMS `0.0602`, and coherent radial fraction
`0.0205%`.  Its kinetic energy was still growing from the initial equilibrium,
so job `356609` extended it to `6 t_dyn`.  In the final dynamical time total
kinetic energy changed only `+0.0071/t_dyn`, Mach RMS decreased
`-0.049/t_dyn`, mean radius changed `+0.0035/t_dyn`, and the coherent radial
fraction was `0.024%`.  Mass and angular-momentum drift from `3` to `6 t_dyn`
were `+1.7e-7` and `0.0318%`.  This is a statistically stationary rotating,
luminous FLD model on the root-32 mesh; job `356614` extends it to `10 t_dyn`.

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
