# WOR-220: application data audit for the FLD paper

Status: archived application results analyzed. The collapse calculation uses an
isolated, opt-in Riemann-solver candidate rather than the fixed publication
source. The extended convection boxes have not met a thermal-relaxation or
resolution-convergence gate. These limits must accompany any paper use.

## Protostellar collapse

The accepted WOR-124 trajectory is
`/home/kosuke/simulation/test/collapse_secondcore_tables_20261207/initial_to_second_core_trajectory.csv`.
Its 3918 rows mix **different temperature definitions**: initial uniform
core (one row), temperature at the density-maximum cell (75 rows, through
cycle 2400), and independent domain maximum temperature (3842 rows from
cycle 2415 onward). `collapse_peak_temperature_audit.py` separates these
into two columns and leaves unavailable values as NaN. It adds direct
same-cell temperatures from 56 accepted saved HDF snapshots (cycles
21390–22540), including eight accepted gate/restart states before the
48 late continuation snapshots. Figure 12 must not label the remaining
late domain maximum history as temperature at the density maximum.

As one example, the archived cycle-22540 HDF (time 1985.734253 code units, SHA-256
`230d9ddea2373c40c0faa14efd0163f250e129f9aa9836730a3d54738d6b85ff`)
allows a direct same-snapshot comparison. The density maximum is
0.031318646 g cm⁻³, with gas temperature 38290.535 K. The independent
temperature maximum is 38337.602 K, 47.066 K (0.123%) hotter, at a cell
one finest-grid spacing (0.000178814 AU) above the density maximum. The
temperature-maximum cell has density 0.031144725 g cm⁻³. The positions are
in `snapshot_peak_geometry.json`. The 48 accepted late saved HDFs give
direct differences of 21.469–64.809 K (median 45.980 K); in each, the
independent temperature maximum is one finest-grid cell above the density
maximum in z. The eight additional accepted gate/restart states
(c21390, 21410, 21450, 21480, 21510, 21790, 21830, 21873)
show coincident maxima in the first five, then a one-cell z offset
with temperature differences 9.559, 13.049, and 18.504 K. These
56 snapshots do not establish same-cell temperature for the
unsaved cycles 2415–21389, gaps among the saved states, or unsaved
late cycles. The Figure 12 candidate `collapse_peak_temperature.pdf` plots
both definitions and leaves unavailable same-cell values blank. No
temperature is inferred from density. The reader and all accepted source
paths are saved in `collapse_snapshot_peaks_hdf5.cpp`,
`collapse_archive_peaks.sbatch`, `accepted_snapshot_paths.txt`, and
`accepted_snapshot_peaks.csv`, `all_snapshot_peaks.csv`,
`collapse_select_accepted_peaks.py`, and
`accepted_snapshot_peaks_extended.csv`; the source HDFs remain on XD.
The all-snapshot archive contains failed and alternate runs; only the
eight gate/restart jobs declared by the selector plus the original
48 accepted late HDFs enter the Figure 12 data. Sparse historical
gate endpoint values were rounded, so selector validation uses both
run lineage and rho/Tmax agreement within 5e-4; selective-HLLE
c21873 requires agreement within 1e-6.

Figure 13's existing `profile_c22540.csv` uses 149 spherical bins with edges
`[0, logspace(-4, 3.7, 150)]` AU, centered on the density-maximum cell of
each snapshot. Density is volume-weighted; temperature and radial velocity
are mass-weighted; magnetic rms is volume-weighted. The radial velocity is
projected from **lab-frame** cell velocity and does not subtract a bulk
velocity for the moving center. At c22540 the center-cell velocity is
approximately `(1.235, -0.112, -0.759)` code velocity units (speed about
0.46 km s⁻¹); a comoving-frame claim would require reprojection. The
archived profile generator is `make_radial_profile.py` in the WOR-124 bundle.
Published profiles must state their cycle/time and weighting.
Across the 56 accepted saved states the density-maximum cell occupies
three distinct positions. Its c21390-to-c22540 displacement is
0.000389716 AU, while the last 48 saved states have an identical
center-cell coordinate. The HDF `Time` attribute is quantized at
roughly 1.22e-4 code-time units in this interval, so a center-motion
speed cannot be robustly differentiated from adjacent saved HDF times.
The center-cell gas velocity quoted above is not that trajectory speed.

The accepted late continuation used isolated candidate commit
`b669a8b3de8b77a8a6f9dc9b6bd4900d6a410eec`, binary SHA-256
`5dc64d0363117dd39c9d95153364aa7fec2659d2907a12ac4a280b4aa02b0cf2`,
with `ATHENA_COLLAPSE_SELECTIVE_HLLE=1`. In its HLLD MHD Riemann solver,
faces whose outer signal speeds straddle zero switch to a two-wave HLLE flux
when either transverse-star denominator has magnitude below
`0.1*abs(ptst)` or either star-state total energy exceeds four times the
larger left/right total energy. Other faces retain HLLD. The candidate does
not alter FLD Newton/diffusion code and has **not** been merged into the
fixed production branch. There is no face-fallback counter in that binary;
the number and fraction of triggering faces are unknown. This is a material
numerical-method disclosure, and the paper should not imply the accepted
second-core run used unmodified HLLD throughout. The c22540 snapshot has
4,179,456 physical cells, zero EOS/opacity table-domain violations, and the
accepted c21873–22553 gas-mass drift is +4.09e-11. It supports the start of
second-core rebound, not a long-term equilibrium or morphology claim.

The candidate EOS table `tomida_extended_nested.tab` (SHA-256
`a76f1e2a9e1dba2b7f99e047c5ac4d36d36169bd6501985ca4eb5b757728c329`) is constructed
from a Tomida-composition H/H₂/He partition-function thermodynamic model,
including dissociation and ionization. The generator samples `(rho,T)`,
computes pressure/internal energy/entropy and thermodynamic derivatives,
then regrids in log coordinates to Athena's seven-field general-EOS table.
Runtime `TempFromRhoEg` interpolates log T; `EgasFromRhoT` uses a 64-step
bisection of the interpolated monotone relation at fixed density;
`DlnTDlnEgasFromRhoEg` uses the local interpolant derivative. Thus
`C_v = e/[T (d ln T/d ln e)_rho]` in energy-density units. `eos_table_clamp`
was false in the continuation. The opacity table
`semenov_optab_extended_rho_m1p2.h5` (SHA-256
`d92fc783ad12b89fa602fbbcb1e86243e63a2a728f661e39535fa633705da377`)
joins Semenov dust to high-temperature
OPTAB gas opacity in log opacity with a smooth transition around the final
dust-evaporation threshold. Semenov density outside its source rows is held
at the nearest row during generation; OPTAB is not extrapolated. Runtime
paired Planck/Rosseland lookups use bilinear log-axis interpolation;
`opacity_table_domain_policy=clamp` was enabled, but the accepted c22540
physical cells produced zero out-of-domain events. The exact candidate
table bytes and their full SHA-256 values, not generator scripts alone,
define this application run. The extended EOS is a model candidate whose
high-density physical fidelity remains open.

Suggested Figure 12 caption: *Maximum density and gas temperature along the
accepted collapse. Blue points give temperature at the density-maximum
cell where available from the early history or 56 accepted saved
states; orange gives the independent domain maximum. Missing same-cell
temperatures remain blank. Across the saved late states the two maxima
are separated by one finest cell and 21–65 K; the five earliest
saved gate states have coincident maxima.*

Suggested text: *The isolated selective-HLLE continuation reaches an inner
rebound consistent with the onset of second-core formation. Its late
temperature history is the domain maximum; 48 directly compared late
snapshots place that maximum one finest cell from the density maximum
after c21790; in the five earlier accepted saved gate states they
coincide.
The extended material tables and opt-in face-local fallback are disclosed
as part of the numerical setup.*

## Stellar surface convection

The adopted open-bottom control snapshots are 96 km at t=90000 and 48 km at
t=97000; the frozen extended-upper-domain snapshots are 96 km at t=94000
and 48 km at t=97500. All use a 6.144×6.144 Mm horizontal box, lower
boundary −1.536 Mm, tabulated NATA material EOS and grey OPTAB opacity.
Old boxes end at +1.536 Mm (64×64×32 and 128×128×64); extended boxes end at
+2.304 Mm (64×64×40 and 128×128×80). The extra 0.768 Mm was initialized by
copying the original volume bit for bit, then adding a columnwise
approximately hydrostatic exponential atmosphere at the last-cell P/rho
with decaying velocities and radiation energy approaching the grey
free-streaming boundary value. It is an initial guess, not a relaxed
atmosphere.

The 96/48 km extended cases used source base commit
`99c8b6d12afd809f4f0ee913d76e3f33588e4ff4`, matching fixed `src`
tree `62db17d416cd7f2e733b134d95f939a7c33746cf`, plus a C++ geometry
allowance for the old control boxes. Frozen source head was
`b23a32d8df293816c91a81774561d4e1e835ac7f`; binary SHA-256
`525405607b444f4bee1e6cda20557278b4d768c2a3d4778483b70713c95de00d`.
The paired EOS and opacity SHA-256 values and Slurm scripts are in
`/home/kosuke/simulation/test/wor212_upper_extension_interim_20261208/repro/README_WOR212.md`.

The bottom uses Rempel HD2 with `PBND=235.97589`,
`s_in_from_profile=false`, and fixed upflow entropy `s_in=1.6625e9`.
Downflow ghost entropy follows the adjacent interior value; the density is
inverted from the actual tabulated `(P,s)` relation. The top has a diode
hydro outflow and a Robin/Marshak radiation condition with
`rad_top_alpha=0.56`. With face diffusion coefficient D and half-cell width
h, the boundary radiation energy is

`E_b = (D E_i + alpha c h E_ext)/(D + alpha c h)`,
`F_b = alpha c (E_b - E_ext)`.

The alpha appears in the actual boundary face flux, not a postprocessing
factor (`src/pgen/simple_convection_lhllc_fld.cpp`, top ghost and history
flux functions). `EtotGrav` is the volume integral of hydro conserved
energy plus radiation energy plus `rho*g*z`. The exact history boundary
ledger includes top/bottom gas energy, advected radiation, diffusive
radiation, and gravitational mass flux. `convection_energy_ledger.py`
integrates the **unsmoothed** archived history values and computes
`R(t)=integral(F_bottom-F_top)dt-[E_col(t)-E_col(t0)]/(A F_sun t_unit)`.
The saved CSV has every time sample. The extended 96 km span t=91000–94098.1
has endpoint R=−0.16405 `F_sun × code time` (mean −5.30e-5 `F_sun`);
the extended 48 km span t=97053.5–97630 has R=+0.11810 (mean
+2.05e-4 `F_sun`). These are the measured closure residuals, not zero;
restart stitching, history output precision, and any unrecorded source
terms should be audited before a stronger budget claim. The earlier frozen
500-code-time endpoint residuals are −4.83e-5 and +2.30e-4 `F_sun`,
respectively, per the WOR-212 audit. Different windows cannot be directly
treated as a time-independent flux measurement.

| Case | Snapshot grid | z top (Mm) | tau=1 gap (km) | late-window top rad / Fsun | late-window top total / Fsun | late-window bottom total / Fsun |
|---|---:|---:|---:|---:|---:|---:|
| adopted 96 km | 64×64×32 | 1.536 | 66.2 | 1.01487 | 1.01916 | 1.01963 |
| extended 96 km | 64×64×40 | 2.304 | 784.9 | 0.87610 | 0.87610 | 0.88997 |
| adopted 48 km | 128×128×64 | 1.536 | 73.5 | 0.86951 | 0.89772 | 0.89901 |
| extended 48 km | 128×128×80 | 2.304 | 795.2 | 0.83554 | 0.83627 | 0.84191 |

The old rows average t=85000–90000 (96 km) and t=92000–97000 (48 km);
extended rows average the last archived ~500 code-time units. They are at
different physical times, and the extended boxes are still adjusting. The
table documents measured states, not isolated domain or resolution effects.
No thermal equilibrium or resolution convergence is claimed.

The density contrast at the **curved** tau_R=1 surface is evaluated
column by column: integrate rho*kappa_R*dz downward from the top,
linearly interpolate density between cell centers bracketing tau_R=1,
then take the horizontal standard deviation divided by the horizontal
mean. All columns cross unity in these four archived snapshots. The
coefficient of variation is 0.0663, 0.0907, 0.1079, and 0.0813 for
adopted96, extended96, adopted48, and extended48 respectively. The
corresponding 99th/1st percentile density ratios are 1.312, 1.437,
1.629, and 1.447. These are different snapshots at different times,
and the contrast is **not** the density variation on a flat z plane.
The reduction and source JSON hashes are in
'convection_tau1_density_contrast.py' and
'convection_tau1_density_contrast.csv'.

`convection_vertical_profiles.py` reads paired full HDF, horizontally
averages T and rho, and imports the archived columnwise Rosseland optical
depth integrated from the top. It reconstructs cell-centered FLD flux
`-c lambda(R) grad(E_r)/(kappa_R rho)` from the *updated* cell state, plus
cell-centered enthalpy, convective enthalpy relative to the horizontal
mean, kinetic and gravitational fluxes. The CSV/PDF give each height of all
four snapshots. These are **diagnostic reconstructions**, not the solver's
lagged numerical face fluxes. For example, the reconstructed near-top
gradient flux can exceed the actual recorded Marshak top face flux; it must
not replace the history boundary term in an energy ledger. The reliable
budget check above uses the actual recorded boundary flux. The extended
snapshots have top Rosseland optical depth of order 2e-6, whereas old top
cells have optical depths 0.17–0.37; the extended tau=1 surface remains
approximately 0.8 Mm below the top.

Suggested Discussion text: *Moving the upper boundary from 1.536 to
2.304 Mm places the photosphere about 0.8 Mm below the boundary at both
resolutions. The archived extended cases have lower emergent radiation
flux than the original boxes, but their boundary flux and column-energy
histories retain measurable transient storage. We therefore use the
extended runs to assess boundary placement and do not infer thermal
relaxation or resolution convergence from these snapshots.*

Suggested supplemental caption: *Horizontally averaged gas temperature,
density, Rosseland optical depth, and reconstructed vertical fluxes in the
adopted and extended 96/48 km boxes. Reconstructed cell-centered radiation
and material fluxes describe the spatial structure; energy-budget closure
uses the recorded numerical boundary-face fluxes instead.*

## Reproduction and adoption

New artifacts in this directory: `collapse_peak_temperature_audit.py`,
`collapse_peak_temperature.csv`, `collapse_peak_temperature.pdf`,
`snapshot_peak_geometry.json`, `collapse_snapshot_peaks_hdf5.cpp`,
`collapse_archive_peaks.sbatch`, `accepted_snapshot_paths.txt`,
`accepted_snapshot_peaks.csv`,
`collapse_archive_all_peaks.sbatch`, `collapse_select_accepted_peaks.py`,
`all_snapshot_paths.txt`, `all_snapshot_peaks.csv`,
`accepted_snapshot_peaks_extended.csv`, `reader_sha256.txt`,
`convection_vertical_profiles.py`,
`convection_tau1_density_contrast.py`,
`convection_tau1_density_contrast.csv`, four
`*_vertical_profiles.csv`, `convection_vertical_flux_profiles.pdf`,
`convection_energy_ledger.py`, two `*_energy_ledger.csv`,
`energy_ledger_summary.json`, `convection_energy_ledger.pdf`.
The scripts take source paths as arguments and fail if an output directory
already exists. The raw HDF, histories, original input, Slurm logs, and
table SHA manifests remain in the archived WOR-124/WOR-212 local packages
and on XD. No new application simulation was run.

From the repository root, the exact reconstruction commands are:

```bash
p=tst/nrfld_validation/wor213_review_20261209
c=/home/kosuke/simulation/test/collapse_secondcore_tables_20261207
v=/home/kosuke/simulation/test/wor212_upper_extension_interim_20261208
python3 "$p/collapse_peak_temperature_audit.py" --trajectory "$c/initial_to_second_core_trajectory.csv" --snapshot "$c/raw_snapshot/selective_hlle_c22540.athdf" --archive-peaks "$p/accepted_snapshot_peaks_extended.csv" --out /tmp/wor220_collapse_rebuilt
python3 "$p/convection_energy_ledger.py" --histories "$v/data/histories" --out /tmp/wor220_energy_rebuilt
python3 "$p/convection_vertical_profiles.py" --snapshot-dir "$v/data/full_snapshots" --profile-dir "$v/data/profiles" --opacity "$v/repro/inputs/opacity_table_rhoT_3p0_6p3.h5" --out /tmp/wor220_vertical_rebuilt
```

Paper adoption: the corrected temperature-definition labeling, 56 archived
late-state peak offsets, source/HLLE disclosure, vertical profiles, boundary equation,
and numerical energy-budget residuals are ready as qualified statements.
The missing portions of the full same-cell temperature trajectory, uncounted HLLE fallback
frequency, and unrelaxed extended convection mean stronger dynamical,
energy-closure, or convergence claims are **not** ready.
