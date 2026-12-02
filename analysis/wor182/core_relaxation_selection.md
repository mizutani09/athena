# Numerical-core relaxation selection

## Scope

The relaxation acts only on the velocity perturbation relative to rigid
corotation.  After the global startup taper ends, it is retained inside the
modified numerical core (`r < 65 R_sun`, with a `35 R_sun` smooth taper).  It
is not a physical viscosity and must not be judged by the material-pressure
force residual alone.  In an FLD model that residual omits radiation pressure.

The production diagnostic is the runtime full-force residual, evaluated after
the FLD face state is current:

```text
gas-pressure force + radiation force + gravity
```

Restart-only snapshots do not refresh the FLD face state and therefore cannot
be used to evaluate this quantity.

## Selection experiment

Compare `relaxation_core_tau = 5, 2, 1` from identical checkpoints over the
same interval:

| model | checkpoint | comparison endpoint |
|---|---:|---:|
| q=0.25 RLOF corotation | 300 | 325 |
| nonrotating | 150 | 175 |

The global relaxation timescale remains 5 code times, but its temporal taper
has already ended at both checkpoints.  Thus only the independently selected
core timescale differs.

Select the *largest* (weakest) timescale that satisfies all of the following:

1. CFL 0.3 completes with FGMRES, without nonlinear/linear breakdown or a
   timestep collapse.
2. The final global and `r < 1.5 R_support` full-force L2 residuals do not
   exceed the tau=5 control.
3. Radial KE, nonradial perturbation KE, interior Mach number, and the stellar
   mass fractions above radial Mach 0.1 and 0.3 are reduced or remain bounded.
4. The source-adjusted total-energy change remains smooth.  Artificial
   corotating-frame KE removal should stay below `2e-4 |W| / t_dyn` during the
   comparison; lower is preferred when two choices control the mode equally.
5. Exterior-envelope motion is not used as a rejection by itself.  The model
   is convective, so localization and mass-weighted energies matter more than
   an isolated maximum Mach number in the surface taper.

The accepted value must then be rerun for at least three dynamical times in
both rotation states, measured after the global startup-relaxation taper has
ended.  Shorter runs are startup and regression checks only; passing their
instantaneous numerical thresholds is not evidence of long-term stability.
A checkpoint is suitable for the binary startup only after the three-dynamical-
time gate.  Persistent core damping in a binary is a separate approximation:
it can absorb waves and angular momentum, so the CE calculation needs either
an undamped handoff or an explicit damping-sensitivity control.

## Baseline at the common endpoint

The tau=5 controls give:

| model | RMS Mach | interior max Mach | radial KE / abs(W) | full-force L2 | KE removed / abs(W) |
|---|---:|---:|---:|---:|---:|
| rotating, t=324.913 | 0.01834 | 0.04927 | 3.96e-6 | 0.00629 | 4.50e-6 |
| nonrotating, t=174.502 | 0.02610 | 0.06930 | 5.75e-6 | 0.00172 | 3.02e-7 |

The comparison jobs are `350509`/`350511` (tau=2) and `350530`/`350531`
(tau=1).  Job `350522` is the one-code-time schema and solver smoke test.

## Undamped handoff audit (2026-12-02)

The AMR communication stop is resolved, but the resulting checkpoints are not
yet accepted as stable stars.  The clean, undamped three-node gates give:

| model | interval | RMS radial Mach | interior maximum | mass with radial Mach > 0.1 | radial KE / abs(W) | full-force L2 |
|---|---:|---:|---:|---:|---:|---:|
| nonrotating | 950--952 | 0.155 | 3.04 | 0.0585 | 3.26e-4 | 0.0332 |
| corotating | 1994--1996 | 0.205 | 2.93 | 0.390 | 3.00e-3 | 0.0181 |

These are not surface-only excursions: too much stellar mass participates,
especially in the rotating model.  They therefore fail the physical gates
even though Newton--FGMRES, CFL 0.3, AMR rebuilds, mass conservation, and
restart output are healthy.

The older core-only-damped histories show that simply retaining the existing
core sink is not a solution.  The nonrotating model remains near RMS Mach
0.16 between `t=950` and `t=982`.  The rotating model grows from RMS Mach
0.055 at `t=775` to 0.205 at `t=1994`, while cumulative core damping removes
about `9.0e-3 abs(W)`.  This is large enough that stronger permanent core
damping would risk changing the binary dynamics without demonstrating a
better equilibrium.

The next discriminating experiments use identical undamped checkpoints:

1. Jobs 353591 and 353592 generate equatorial diagnostic slices to localize
   radial KE, Mach number, and force imbalance by radius.
2. Jobs 353593--353596 compare temporary whole-star velocity relaxation with
   tau=5 and tau=2 over the same five-code-time interval.  Core-only damping
   is disabled so the response of the global mode is isolated.
3. Jobs 353583 and 353584 are undamped multi-dynamical-time controls.  They
   require the completed three-node preflights 353434 and 353437 in their
   launch provenance.
4. If whole-star damping reduces velocity but the full-force residual remains,
   the next model change must target the equilibrium map: reconstruct material
   pressure/radiation energy against the discrete gravity plus FLD force, then
   repeat a debug gate.  Increasing damping is not a root fix in that case.
5. If both velocity and force residual fall but the mode returns after damping
   is removed, compare slower damping tapers and time-averaged relaxed maps.
   Only an undamped checkpoint that remains within the gates for at least
   three dynamical times is eligible for the CE handoff.

The long-run launcher now rejects M/P bulk or large-queue launches unless a
completed debug/test preflight job is supplied through `WOR182_PREFLIGHT_JOB`.

## Control and damping response (2026-12-03)

The undamped nonrotating control 353583 completed `t=952--1626` on five nodes.
It is numerically healthy but physically fails the stability gates:

| quantity | start | end |
|---|---:|---:|
| RMS radial Mach | 0.155 | 0.286 |
| stellar mass with radial Mach > 0.1 | 0.0585 | 0.484 |
| radial KE / abs(W) | 3.30e-4 | 4.73e-3 |
| nonradial perturbation KE / abs(W) | 7.37e-5 | 1.62e-3 |
| full-force L2 | 0.0331 | 0.0169 |

The force residual falls while kinetic energy and the participating mass grow.
Thus a persistent static force error is not the sole driver; a large inherited
mode survives in a model whose mean force balance improves.  The rotating
control 353584 shows the same trend while still running: by `t=2331`, RMS
radial Mach is 0.236, the mass fraction above Mach 0.1 is 0.578, and nonradial
KE is `4.32e-3 abs(W)`.

Restart-slice localization is also different in the two models.  In the
nonrotating checkpoint, 57.3% of equatorial radial KE lies inside 100 R_sun,
mostly between 20 and 65 R_sun.  In the rotating checkpoint only 11.3% lies
inside 100 R_sun; 43.3% lies between 400 and 800 R_sun.  Force values from
these restart-only slices are not used because their FLD face state is stale.

Temporary whole-star damping gives a useful discriminant:

| model | tau | final RMS radial Mach | final mass fraction above Mach 0.1 | final radial KE / abs(W) | final full-force L2 |
|---|---:|---:|---:|---:|---:|
| nonrotating | 5 | 0.0592 | 0.0380 | 8.08e-5 | 0.0341 |
| nonrotating | 2 | 0.0146 | 0.00564 | 1.09e-5 | 0.0372 |
| rotating | 5 | 0.0766 | 0.129 | 4.30e-4 | 0.0184 |
| rotating | 2 | 0.0178 | 0.00260 | 2.49e-5 | 0.0199 |

Tau=2 removes the large-amplitude velocity field without improving the
instantaneous full-force residual.  Jobs 353968 and 353969 therefore test the
on-to-off taper itself on the debug/test queue.  Dependent jobs 353970 and
353971 perform a 0.5-dynamical-time full-damping phase followed by a
one-dynamical-time smooth taper and a short undamped handoff.  They are model
construction runs, not stability acceptance runs; their final checkpoints
must still pass a new debug gate and at least three undamped dynamical times.

After the EOS-consistent stratification audit identified the fast bulk
buoyancy instability in the source profile, unstarted jobs 353970 and 353971
were cancelled.  Damping the same superadiabatic profile would suppress its
response without removing the cause.  The replacement path is the separately
constructed material+radiation mixture-isentrope candidate, first through an
exact-resolution debug gate and then through at least three continuously
recorded undamped dynamical times.
