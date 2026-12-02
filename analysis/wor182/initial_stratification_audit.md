# WOR-182 initial-stratification audit

## Result

The dominant growing motion is consistent with the thermodynamic
stratification of the mapped model, not with an under-resolved softened core.
The source SCF barotrope preserves total pressure and density, but Athena++
reinterprets that pair with the Tomida material EOS plus LTE radiation.  The
resulting temperature gradient is superadiabatic over almost the whole
convective envelope.

`audit_initial_stratification.cpp` solves

`P_material(rho,T) + a T^4/3 = P_SCF`

at every source-profile point.  It then compares the radial
`d ln(T)/d ln(P_total)` with the adiabatic derivative of the *combined*
material+radiation entropy,

`s_total = s_material + 4 a T^3/(3 rho)`.

The latter is evaluated by finite differences along a constant-`s_total`
curve using the same seven-field material EOS table as Athena++.  Positive
`nabla_profile - nabla_ad,mixture` is Schwarzschild-unstable in this
composition-fixed audit.

## Quantitative localization

For the rotating q=0.25 RLOF model, 97.37% of valid equatorial radial samples
are superadiabatic.  A spherical-shell mass estimate gives:

| radius (Rsun) | approximate mass fraction | unstable fraction in bin | maximum superadiabaticity |
|---:|---:|---:|---:|
| 0--20 | 0.00209 | 1.000 | 0.0188 |
| 20--50 | 0.01676 | 1.000 | 0.0226 |
| 50--65 | 0.01229 | 1.000 | 0.0241 |
| 65--100 | 0.03334 | 0.877 | 0.00293 |
| 100--200 | 0.12115 | 1.000 | 0.00443 |
| 200--400 | 0.29755 | 1.000 | 0.00830 |
| 400--800 | 0.44254 | 1.000 | 0.110 |
| 800--1000 | 0.07417 | 0.995 | 0.480 |

The 400--800 Rsun bin is especially important: it contains about 44% of the
shell-mass estimate and also contains 43.3% of the rotating restart's
equatorial radial kinetic energy.  The nonrotating source gives the same
qualitative result; 99.53% of valid radial samples are superadiabatic and the
400--800 Rsun bin is fully unstable.

The direct buoyancy audit gives the same timescale conclusion.  Using
`N^2 = g[(1/Gamma1) dlnP/dr - dlnrho/dr]` with the combined material+radiation
adiabatic `Gamma1`, the original rotating equatorial source has a minimum
convective e-folding time of `0.37 t_dyn` over 100--200 Rsun and `0.66 t_dyn`
over 400--800 Rsun.  The mean over 100--800 Rsun is `1.11 t_dyn`.  Growth over
the observed few dynamical times is therefore expected from the initial
stratification, without invoking a numerical failure.

The very large peak near the artificial surface taper is not representative
of the bulk envelope.  The 100--800 Rsun result does not depend on that peak.
The shell-mass numbers use one ray and are localization estimates rather than
the exact 3D mass integral.

## Resolution discriminator

The pre-FLD HD L3/L4 comparison already doubled the cells per core-support
radius from 15.1 to 30.2.  Both ran to 1.5 dynamical times, while L4 did not
systematically reduce the kinetic-energy or radius response.  L3 and L4 had
maximum radial kinetic energies of `2.97e-5` and `3.30e-5 |W|`, respectively.
This rules out simple core under-resolution as the leading explanation for
the much larger FLD-era motion.

## Coherent mode discriminator

The history contains the total stellar radial momentum.  Defining the
coherent bulk radial energy as

`K_coherent = P_r^2/(2 M_star)`,

only 1.20% of the final nonrotating radial kinetic energy in job 353583 is in
the globally coherent component (maximum 1.25%).  In the live rotating job it
was 2.56% at `t=2560.5`.  Most of the radial kinetic energy is therefore not a
single homologous collapse/expansion mode.  This is consistent with resolved
convection or multi-mode envelope motion.  The relaxation analyzer now emits
`coherent_radial_ke_over_radial_ke` so this distinction is preserved in all
later acceptance reports.

The duration also needs physical context.  For the 21 Msun, 895 Rsun model,
`sqrt(G M/R) = 6.69e6 cm/s`.  The rotating run's late RMS Mach near 0.24
corresponds to a characteristic speed near `1.60e6 cm/s`, so one full-radius
crossing estimate is about `3.76 t_dyn`.  The synchronous rotation period is
`15.15 t_dyn`.  The target time of job 353584 is about `6 t_dyn` only as an
absolute simulation clock: its undamped history starts at code time 1996 and
ends at 2820, so the independently auditable segment is only `1.75 t_dyn`.
Earlier construction and relaxation time must not be counted as undamped
validation.  The analyzer now reports history duration separately from the
absolute final time and labels every segment shorter than `3 t_dyn` as
`preflight_only`.  Statistical stationarity, not the absolute clock alone,
remains necessary.

## Construction experiment

A separate repository,
`/home/kosuke/simulation/mhd/BSCF-rsg-wor182-tabulated-barotrope`, constructs a
barotrope directly from constant total material+radiation entropy.  It leaves
all earlier BSCF repositories unchanged.  The tuned entropy normalization is
`0.98665`; a 4096-point log-density table removes derivative noise from the
original 429-point sampling.  The `nr=16384`, `nmu=16` nonrotating and
q=0.25-corotating SCF models both converge.  Their scalar-virial residuals are
`9.48e-7` and `1.12e-6`, and their Poisson L2 residuals are `3.46e-9` and
`3.61e-9`, respectively.

Over 100--800 Rsun the mean absolute mixture-superadiabaticity is `2.10e-5`
for the nonrotating ray and `1.59e-5` at the rotating equator.  The 95th
percentiles are `2.70e-6` and `2.82e-6`; rare interpolation-knot values make
the maxima less representative.  This is a two-to-three-order-of-magnitude
reduction from the original bulk mismatch.  A surface-taper scan selects
`Gamma=1.50`: every rotating ray closes, the mass change is `2.65e-4`, the
moment-of-inertia change is `3.30e-3`, and the maximum zero-density radius is
`9.98e13 cm`.

The buoyancy timescale provides an independent discriminator.  In the
mixture-isentrope rotating equator the shortest formally unstable value over
100--800 Rsun is `1.55 t_dyn`, and most points are nearly neutral (the mean of
the finite formal growth times is hundreds of `t_dyn`).  Thus the candidate
removes the fast bulk instability while leaving the same core approximation,
mass, radius, rotation rate, EOS, and LTE radiation split.

There is a physical tradeoff.  Extending the core-cut entropy unchanged to
the photosphere gives a roughly 21000--24000 K outer endpoint rather than the
MESA 3564 K photosphere.  Matching the original total mass and radius requires
an entropy normalization near 0.987, but remains hot.  Lower normalizations
that approach the cold surface cannot reproduce the requested mass and radius
with a positive point-core mass.  Thus a cold, hydrostatic, everywhere-static
RSG envelope is not simultaneously compatible with this one-component
barotrope, this material EOS, LTE radiation, and the original mass/radius.

## Decision

The main production path should not erase the envelope motion with permanent
drag or interpret all radial Mach growth as numerical failure.  It should:

1. finish slow velocity relaxation and remove it smoothly;
2. evolve without damping for at least three dynamical times;
3. require bounded global radius, mass, angular momentum, and energy;
4. distinguish coherent pulsation from noncoherent convective kinetic energy;
5. test statistical stationarity of radial and nonradial kinetic energies;
6. retain L4/surface-resolution and zero-luminosity runs as numerical and
   driving controls, not as the default cure.

The mixture-isentrope model remains a useful controlled comparison, but its
hot surface means it must not silently replace the MESA-like production star.

## Reproduction

```sh
c++ -std=c++17 -O2 -Wall -Wextra -pedantic \
  analysis/wor182/audit_initial_stratification.cpp \
  -o /tmp/audit_initial_stratification

/tmp/audit_initial_stratification \
  data/eos/rsg_tomida2013_material_eos.tab \
  data/ic/rsg21_mesa_scf_corecut7p00_q025_corot_nr16384_taper_rho3e-9_gamma5_3_atm1p7e-11_t1e4.csv \
  /tmp/wor182_initial_equator.csv /tmp/wor182_initial_polar.csv
```
