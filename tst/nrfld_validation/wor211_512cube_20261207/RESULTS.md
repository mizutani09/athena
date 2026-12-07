# WOR-211: 512³ production verification

## Fixed code, resources, and provenance

All three accepted runs used source commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`, and the same double
precision XD2000 binary SHA-256
`9fd3d9bc42bdc001cb578b42022f058b603697188512b93dd87fcc2498706ce5`.
No Athena++ source, solver algorithm, default, or paper TeX was changed.

Each 512³ Cartesian run used 20 XD2000 nodes, 2048 MPI ranks, cubic 32³
MeshBlocks and cubic cells. The pulse physical end time was code time
`906.75278` (about `4.80056e-5` s); the static-equilibrium end time was code
time `1888.84724652487` (`1e-4` s). Inputs, placement, build/module records,
source/binary/input SHA, Slurm metadata, full solver logs, history, peak rank
RSS, and restart checks are in the three `raw/wor211_*_logs.tar.gz` archives.
The original final HDF5 fields are retained on XD2000 under
`/work/mizutaniks/wor211_512cube_20261207/production/`; their SHA-256 hashes
are in `analysis_512cube/summary_512cube.json`. They are about 15 GB each and
are not duplicated in GitHub.

The static-equilibrium run reached its end time in one Slurm stage. The two
pulse runs used one restart each. `audit_stage_logs.py` checked every physical
cycle across stages and excluded only the zero-dt initialization log at a
restart boundary. All three complete solver histories passed, with no backup
events or relaxed linear acceptances. Every true FGMRES residual was below
the recorded `1e-8` target, and final nonlinear residuals were
within `1e-8`. The static equilibrium has zero Newton iterations per step
because its residual is already at roundoff; the accepted pulse runs used
FGMRES+MG normally.

| Case | Physical cycles | Newton iterations | FGMRES/MG cycles | Peak rank RSS (MiB) |
|:--|--:|--:|--:|--:|
| Static equilibrium | 154,894 | 0 | 0 | 739.3 |
| Pulse, static frame | 28,620 | 57,671 | 128,561 | 774.2 |
| Pulse, moving frame | 29,421 | 59,263 | 131,602 | 767.5 |

## Advection of a radiation pulse

The static and moving 512³ calculations used the same x initial profile,
domain, 2 cm x-cell width, material parameters, 10⁶ cm/s imposed moving-frame
speed, solver settings, and physical end time as the accepted 512×4×4 run.
The initial state was uniform in y and z. At the common final time, the
moving-frame profile was shifted by only the prescribed `v₀t=48.0056173` cm
and its velocity by `v₀`; no fitted translation or amplitude scaling was used.

| Quantity | Old 512×4×4 pulse-contrast relative L1 | New 512³ | Existing limit |
|:--|--:|--:|--:|
| Density | 1.266×10⁻⁴ | 1.584×10⁻⁴ | 1.0×10⁻² |
| Gas temperature | 6.734×10⁻⁵ | 1.044×10⁻⁴ | 1.0×10⁻² |
| Radiation energy | 5.516×10⁻⁵ | 1.059×10⁻⁴ | 1.0×10⁻² |

The maximum velocity mismatch after subtracting the imposed speed was
`656 cm/s` (`0.00656 km/s`, 0.0656% of the imposed speed), below the existing
1% criterion and close to the old `0.00710 km/s` result. The largest
pointwise relative density difference between the two new frames was
`4.03e-5` (0.00403%). The y-z range was exactly zero in the final double
precision field for density, velocity, gas temperature, and radiation energy
at every x cell. Mass and total energy relative drifts were at most
`1.6e-14` across the two frames.

The old and new static-frame x profiles differ by `1.85e-5` relative L1 in
density and `2.49e-5` in gas temperature; moving-frame results are comparably
close. These are descriptive old/new comparisons because the 2026-11-03
reference used an earlier source state and different HDF5 precision. The new
static/moving comparison is the primary accepted 512³ test.

`analysis_512cube/final_profiles_512cube.csv` contains the 512-cell x profile,
shifted moving solution, and differences for all relevant fields. Figure 10
candidates are `pulse_profiles_512cube.pdf` and
`pulse_relative_difference_512cube.pdf`. The figures use
the existing validation plot style. The transverse-uniformity, conservation,
old/new, and HDF5 SHA results are in `summary_512cube.json` and
`comparison_512cube_vs_thin.json`.

## Static gas–radiation pressure equilibrium

The accepted 64×64×4 xy Gaussian state was extended uniformly along z to
512³, preserving the physical x/y domain, total-pressure construction,
opacities, solver settings, and end time. The cell width decreased by 8 in x/y.
The old run used 12,168 cycles; the new run used 154,894 to reach the same
physical time.

At the final double precision HDF5 output, the maximum speed was
`5.499e-7 cm/s` and the maximum Mach number `1.906e-14`. Among 15,491 history
samples (every ten cycles), the largest recorded speed was also
`5.499e-7 cm/s`; using each sample's minimum gas temperature gives a
conservative recorded Mach upper bound `2.255e-14`. The total-pressure
spatial range divided by its mean was `6.892e-16`. Maximum pointwise density
drift from the analytic initial state was `4.285e-15`; relative mass and total
energy drifts were `-6.889e-14` and `4.641e-14`. The z-range was exactly zero
for density, gas temperature, and total pressure. All are well inside the
previously accepted static-equilibrium limits. The old 64×64×4 maximum speed
was `7.52e-8 cm/s`; both are physically negligible. This validates a z-uniform
2-D equilibrium embedded in a full 3-D mesh, not an asymmetric 3-D state.

## Analysis and exceptions

The final HDF5 streaming analysis was run on an XD2000 compute node as Slurm
job `358429`, using Python 3.9, h5py 3.14.0, and NumPy 2.0.2 from staged
wheels. The job completed successfully and the combined scientific status in
`summary_512cube.json` is **passed**. The HDF5 checks require a 512³ root grid,
32³ MeshBlocks, float64 fields, finite positive thermodynamic state, the
unchanged final time, and full cell coverage. Source HDF5 files remain on XD.

Three earlier **analysis-only** attempts are preserved in
`raw/wor211_analysis_attempts.tar.gz`: job `358415` used a Python executable
absent from compute nodes; job `358421` reached the end of field processing
but could not serialize a NumPy boolean; job `358426` was canceled when the
correct accepted 512×4×4 reference and its 1% criteria were located. These
were not simulation failures and no physical run was repeated. The final
analysis used the correct old 512×4×4 and 64×64×4 reference files in
`reference/`, with their checksums in `reference/SHA256SUMS.txt`.

Reproduce the field metrics with `run_field_analysis.sbatch` on the XD files,
then use `compare_thin_512cube.py` and `plot_512cube_from_csv.py` on the
downloaded summary/CSV. `analyze_static_history.py` recomputes the recorded
in-run velocity and Mach bound. The complete logs and analysis metadata are
archived; no performance optimization or strong-scaling work was done.

## Paper handoff

“We repeated the moving radiation-pulse test on a 512³ Cartesian mesh while
retaining the original x resolution and physical parameters. After the
prescribed frame shift, the density, gas-temperature, and radiation-energy
pulse-contrast relative L1 differences were 1.58×10⁻⁴, 1.04×10⁻⁴, and
1.06×10⁻⁴. The transverse directions remained uniform to double precision.
In the 512³ static gas–radiation equilibrium, the maximum final Mach number
was 1.91×10⁻¹⁴, and total pressure and conserved quantities remained constant
to near roundoff over the original physical duration.”
