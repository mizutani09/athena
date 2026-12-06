# Reduced stability screens

## Controlled follow-ups submitted on 2026-12-06

All four new runs start from the same nonrotating m8.0066/r129 profile,
retain material-table EOS, mixed-frame FLD, CFL 0.3 and FGMRES(40)/400,
and target 10 t_dyn. The reference is luminous root32, box +/-1200 R_sun,
surface L1 (356612, extended by 356832). Launch recipe:
`analysis/wor182/xd_reduced_controls_20261206.sh`.

| isolated change | M-debug preflight (completed) | M-bulk-a long run | purpose |
|---|---:|---:|---|
| box +/-1800 R_sun | 356837 | 356840 | match rotating root-grid spacing/domain |
| surface L2 | 356838 | 356842 | resolve surface transport and force gradients |
| core heating 0.5 L | 356839 | 356843 | test sensitivity of expansion to thermal driving |
| temporary velocity relaxation | 356841 | 356844 | distinguish mapping transients from persistent evolution |

Long jobs request 2 nodes / 112 ranks and a 4-hour limit each, not a
4-hour runtime prediction. Preflights completed ten CFL-selected steps:
matched box 25 s, L2 46 s, half heating 21 s, relaxation 21 s. L2 grew to
568 blocks versus 176 for L1. These short checks establish startup health,
not stellar stability. Histories and actual runtimes will decide subsequent
extensions. All results are still pending at submission.

Relaxation uses tau=0.1 t_dyn until 2 t_dyn and a linear decline of its
coefficient to zero at 5 t_dyn, with no permanent core drag. This is inspired
by, but is not the exponential-timescale prescription of Ohlmann et al.
Only the final five undamped dynamical times are admissible for its stability
comparison. Half heating is a diagnostic, not a replacement stellar luminosity.

### Profile and literature audit

The existing C++ stratification audit was rerun on the exact nonrotating
profile (SHA-256 7cc6a7ebfbb474eea5fe347179ea5f4c6e4f26f681675886414e9e8df2dbaafc).
Its CSV now also records H_P=P/(rho g_eff), where g_eff is inferred from the
profile pressure derivative, not from the discrete 3D gravity solve.
Minimum H_P is 38.69 R_sun below 129 R_sun, 54.83 between 129 and 400,
78.92 between 400 and 800, and 34.54 beyond 800. Nominal surface cell widths
are 37.5 (L1), 18.75 (L2), and 9.375 R_sun (L3) on the +/-1200 root32 mesh.
Thus the outer minimum spans only 0.92, 1.84, or 3.68 cells respectively.
These are profile/nominal-level estimates; actual AMR coverage must also be
checked. The core has its independent L3 hierarchy.

The transport audit, using L=4.4525757144e38 erg/s and the actual heating
radius 8.9658989327023711e12 cm, estimates mean L_diff/L of 0.212 at
100--200 R_sun, 0.152 at 200--400, and 0.061 at 400--800. The corresponding
dimensional convective Mach scales are 0.099, 0.132, and 0.311. These are
initial-profile diffusion estimates and the order-of-magnitude scaling
(L_conv/(4 pi r^2 rho))^(1/3), not measured fluxes or saturated velocities.
They imply substantial convective transport is required. They do not alone
prove why the simulated radius increases.

Relevant methods and their application here:

- [Ohlmann et al. 2017](https://arxiv.org/html/1612.00008v1): core replacement,
  EOS-consistent reconstruction, pressure-scale-height resolution, and a
  damping-free validation interval. Their numerical cell-count criterion is
  scheme-specific and cannot be used as a convergence guarantee for 4wz+FLD.
  Their convective models also illustrate why growing noncoherent motion
  alone does not establish failure. This motivates the L2 and relaxation controls.
- [Lau et al. 2025, section 2.5](https://arxiv.org/html/2503.20506v2): mechanical
  equilibrium does not imply thermal equilibrium; nonuniform radiative
  luminosity can produce delayed entropy redistribution and convection.
  Their default photospheric/nuclear treatment differs from ours. This
  motivates the luminosity control and a radial flux/entropy budget, rather
  than assuming that several quiet dynamical times establish thermal balance.
- [Freytag et al. 2017](https://doi.org/10.1051/0004-6361/201629594): global
  radiation-hydrodynamic convective models with softened cores; localized
  core drag and gradual luminosity changes are possible numerical preparation
  strategies. Permanent drag is not adopted here because it would require
  measuring its effect on envelope transport and the intended CE initial state.
- [Kaeppeli & Mishra 2016](https://doi.org/10.1051/0004-6361/201527815) and
  [Kaeppeli 2022 review](https://pmc.ncbi.nlm.nih.gov/articles/PMC9581881/):
  well-balanced gravity/pressure discretization targets spurious flow at its
  numerical source. This remains a separate implementation option if force
  residuals persist under refinement; it is not interchangeable with initial
  hydrostatic reconstruction or physical thermal equilibrium.

Decision after these runs: compare several late-time windows of radius,
mass, energy, angular momentum and radial/nonradial kinetic energies. If L2
materially changes the result, perform L3 and measure actual H_P/dx coverage.
If heating sensitivity dominates, measure radial radiative plus enthalpy
fluxes and entropy accumulation before adjusting the envelope entropy or
photospheric matching. Existing taper diffusion/exchange histories are local
volume diagnostics, not the escaping stellar luminosity; do not infer global
thermal balance from them alone. No opacity smoothing is justified solely
by a physical opacity bump. A knot-correlated numerical defect would need
to be demonstrated first.

## Status reassessment on 2026-12-06

Later histories supersede the provisional stationarity statements below.
Job 356614 (rotating, luminous, root32) reached 10 dynamical times, but its
mean radius grew another 2.0% between 6 and 10 dynamical times. The final
one-dynamical-time radius slope is +0.00665/t_dyn and total kinetic-energy
slope +0.0763/t_dyn. This establishes numerical survival and bounded motion
over the tested interval, not full thermal or statistical stationarity.
Continue to 20 dynamical times to test persistent expansion.
Submitted job 356833 (2 nodes, M-bulk-a, 2-hour limit), after completed
M-debug restart test 356831. Nonrotating extension job 356832 targets
10 dynamical times with the same resources, after M-debug test 356830.
Both retain CFL 0.3, FGMRES restart 40 / maximum 400 iterations, no damping,
and the pinned binary 6615c99853f5fb45c22dc87f795ecd47a54150d50daf435f97c4dec2a9a983b0.

Job 356616 (nonrotating, no core heating, root32) reached 10 dynamical times
with radial Mach RMS 0.0350 and final radius slope +0.00115/t_dyn. This is a
promising nearly stationary control. Job 356612 (nonrotating, luminous,
root32) reached 3 dynamical times with Mach RMS 0.0749, but total kinetic
energy is still growing at +0.717/t_dyn. Continue this case to 10 dynamical
times before deciding whether the initial convective growth saturates.

Core heating on/off is not FLD on/off: all these runs retain FLD. Rotation
comparisons also have different domain half-widths (1200 versus 1800 R_sun),
so equal root cell counts do not constitute a matched spatial-resolution
comparison. A matched-grid check remains necessary before attributing the
different amplitudes to rotation alone. Drift values from continuation-only
analyses are relative to that segment's first sample, not the original star.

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
