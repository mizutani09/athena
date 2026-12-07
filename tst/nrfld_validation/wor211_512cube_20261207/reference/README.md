# Thin-domain reference results

These files are copies of the previously accepted 2026-11-03 runs, preserved
with SHA-256 hashes in `SHA256SUMS.txt` for comparison with the 512³ runs:

* `old_pulse_512x4x4_summary.json` and the byte-preserving compressed
  `old_pulse_512x4x4_profiles.csv.gz` came from
  `/mnt/d/output/rad/validation_advection_pulse_20261103/`. The effective
  grid was 512×4×4 and the accepted moving/static pulse criteria were 1%
  pulse-contrast relative L1 and 1% of the imposed speed for velocity.
* `old_static_64x64x4_summary.json` came from
  `/mnt/d/output/rad/validation_static_equilibrium_20261103/`. The effective
  grid was 64×64×4. Its acceptance criteria for pointwise pressure/state
  drift, spurious velocity, and conservation are retained in the JSON.

The old source state and HDF5 output precision differ from the fixed 2026-12-07
code, so old/new profile differences describe the results and do not isolate
the effect of changing transverse grid size.
