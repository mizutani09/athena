# WOR-182 initial-stratification audit

## Result

The dominant growing motion is thermodynamic rather than a solver failure or
an under-resolved softened core.  Two distinct effects have now been
separated.  The original source SCF barotrope was superadiabatic when Athena++
reinterpreted its pressure and density with the Tomida material EOS plus LTE
radiation.  A corrected constant-mixture-entropy barotrope removes that
mismatch, but a luminous model is still convectively driven because its
adiabatic temperature gradient cannot carry the imposed luminosity by FLD
diffusion alone.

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

### Fixed-gamma inner continuation

The first mixture-isentrope candidate still continued inward from the
`7.0026 Msun` cut with one gamma-law tangent.  That approximation is not
isentropic for the tabulated material+radiation mixture: its effective gamma
varies with density.  The audit localized the resulting mismatch to the same
deep envelope that dominates the later kinetic energy.  For the nonrotating
model, the mean `nabla_profile - nabla_ad,mixture` was `2.02e-3` at 0--20
Rsun, `1.37e-3` at 20--50 Rsun, and `5.59e-4` at 50--65 Rsun.  The shortest
formal growth time was `0.12 t_dyn` at 20--50 Rsun.

The corrected BSCF branch tabulates the identical total-entropy curve inward
to `rho=1e-4 g cm^-3` instead of imposing a constant gamma.  At `nr=16384`,
the corresponding mean mismatches are `1.91e-7`, `8.55e-7`, and `9.19e-7`;
the shortest 20--50 Rsun growth time rises to `0.45 t_dyn`.  The rotating
equator and pole show the same removal of the systematic positive bias.  Its
SCF virial residuals are `9.58e-7` (nonrotating) and `9.23e-7` (rotating).
The remaining alternating-sign pointwise excursions are consistent with
piecewise interpolation and require evolution tests rather than further
permanent damping.

This also separates the table-smoothing question from the main cause.  The
material EOS values are continuous and smooth along the deep-envelope state
path.  Opacity has derivative bends, but the initial 20--200 Rsun envelope is
deep in the diffusion limit, where the opacity cancels out of the leading
FLD radiation force.  EOS or opacity smoothing is therefore retained only as
an A/B diagnostic if the corrected profile still develops a spatially
correlated table-knot artifact; the source tables are not modified by the
current correction.

A sampling-only control increased the mixture barotrope from 4096 outer +
1024 inner nodes to 16384 outer + 4096 inner nodes.  At identical `nr=4096`,
the 20--50 Rsun mean mismatch remained `9.69e-7`, the maximum changed only
from `1.518e-4` to `1.516e-4`, and the shortest formal growth time remained
`0.417 t_dyn`.  Thus further barotrope oversampling does not remove the rare
pointwise excursion.  Its alternating sign and unchanged amplitude are
consistent with underlying bilinear-EOS derivative knots and radial finite
differences, but there is no coherent positive bias.  Smoothing is justified
only if the evolution localizes persistent grid-scale power at those states.

### Evolution of the corrected nonrotating profile

Job 355037 evolved the corrected inner-isentrope profile without velocity
damping for 3.031 dynamical times at CFL 0.3.  It completed normally: the mass
drift was `-6.92e-7`, the source-adjusted total-energy change was
`-9.53e-5 |W|`, and FGMRES and Newton solves showed no breakdown.  It is not,
however, a static star.  The final RMS Mach number was `0.1079`, radial and
nonradial kinetic energies were `1.856e-3` and `4.847e-4 |W|`, and the mean
radius grew by 2.25%.  The late-time kinetic-energy slopes remained positive.

Only 0.46% of the final radial kinetic energy was in the coherent bulk radial
mode.  The motion is therefore multi-dimensional rather than a homologous
collapse or pulsation.  An equatorial restart slice at the final time places
72.3% of the radial kinetic energy inside 100 Rsun and 70.8% in 20--100 Rsun.
The largest-Mach cells move from roughly 100--170 Rsun during the first
dynamical time to 300--400 Rsun by three dynamical times, but the kinetic
energy remains deep.  The onset density is near `1e-6 g cm^-3`, more than two
orders of magnitude above the `3e-9 g cm^-3` surface taper.

The corrected profile delays but does not remove the motion.  Relative to the
old fixed-gamma inner continuation, the new RMS Mach number is lower by about
20% at one dynamical time (`0.0384` versus `0.0479`) and the radial kinetic
energy is lower by about one third (`6.40e-4` versus `9.59e-4 |W|`).  By three
dynamical times it nevertheless reaches the same qualitative state.  The
fixed-gamma defect was real but was not the dominant remaining driver.

### Radiative-flux constraint

`audit_radiative_transport.cpp` evaluates the spherical diffusion criterion

`nabla_rad = 3 kappa_R L(r) P / (16 pi a c r^2 T^4 g)`

using the same Rosseland-opacity table as Athena++, the corrected nonrotating
stratification, and the exact enclosed fraction of the core heating kernel.
For `L = 4.4525e38 erg/s = 1.163e5 Lsun`, every sampled point from 0 to 800
Rsun has `nabla_rad > nabla_ad`.  Representative results are:

| radius (Rsun) | mean `nabla_rad/nabla_ad` | diffusive `L/L(r)` | dimensional convective Mach scale |
|---:|---:|---:|---:|
| 50--65 | 10.34 | 0.098 | 0.080 |
| 65--100 | 5.93 | 0.175 | 0.087 |
| 100--200 | 4.59 | 0.223 | 0.098 |
| 200--400 | 6.31 | 0.159 | 0.132 |
| 400--800 | 36.50 | 0.064 | 0.312 |

Thus diffusion transports only 12--22% of the imposed luminosity through the
65--400 Rsun region.  The remainder must be carried by convection or by a
thermal restructuring of the star.  The order-of-magnitude estimate
`v_conv^3 = (L-L_diff)/(4 pi r^2 rho)` gives Mach 0.08--0.16 in the region
where the simulation first grows, close to the measured final RMS Mach 0.108.
This agreement is not a calibrated mixing-length prediction, but it is a
strong causal discriminator.

Opacity-table smoothing cannot by itself cure this flux imbalance.  At
100--400 Rsun the Rosseland opacity would need to fall by a factor of roughly
4--6 to make the imposed luminosity radiatively subcritical, much larger than
the local interpolation-knot variations.  Opacity smoothing remains useful
only if a spatial diagnostic reveals grid-scale locking to table knots.  A
zero-core-luminosity evolution is the decisive A/B control for the flux-drive
interpretation.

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
drag or interpret all radial Mach growth as numerical failure.  With a
physical RSG luminosity, the acceptance target should be a statistically
stationary convective envelope rather than a zero-velocity star.  It should:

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

mpicxx -std=c++17 -O2 -Wall -Wextra -Wpedantic \
  -I/usr/include/hdf5/openmpi \
  analysis/wor182/audit_radiative_transport.cpp \
  /usr/lib/x86_64-linux-gnu/libhdf5_openmpi.so -lz -ldl -lm \
  -o /tmp/audit_radiative_transport

/tmp/audit_radiative_transport \
  data/opacity/rsg_gray_opacity_t7.h5 \
  /tmp/wor182_table_audit/new_nonrot_eq.csv \
  4.452518203002e38 /tmp/wor182_radiative_transport.csv \
  4.5207406562668779e12
```
