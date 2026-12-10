# WOR-224 WENO-MZ release candidate

This directory contains the audit, matched inputs, analysis scripts, and
results for exposing `time/xorder=wenomz` in the FLD paper code. The exact
source used for the runs is commit `ab8b4fb244f2aa253872b7ded6ec707f6ab9d46e`,
`src/` tree `496ec9e92483946e26b319bac72d81449b4a1792`. Later commits on
this branch add only this validation material; their `src/` tree is unchanged.
The fixed publication baseline for comparison is `54494e9ee31c8abf87e2a7b9429748516383dd5d`.

Scope update (2026-12-11): the author stopped the optional v4/v8 speed sweep.
The four static and four v1 moving 128-grid runs are complete and form the
primary comparison. The 16-case runner remains for provenance, but its
remaining high-speed cases are not a release gate. The XD 512³ pilot job
361983 includes only static and v1 moving cases at 10 nodes/1024 ranks.
The older 20-node job 361868 was canceled before starting. See
`PAUSE_STATUS_20261210.md` for the current status.

## Small pulse matrix

The 16 files in `inputs128/` are four static controls and four reconstructions
at each of three imposed velocities. They are generated from the earlier
WOR-224 pulse template by `prepare_pulse_matrix.py`. The matrix uses a
128×8×8 grid, 8³ blocks, RK2, double-precision HDF5, a single candidate
binary, and four MPI ranks per run. In a build configured with
`--prob=nrfld_advect_radiation_pulse --eos=adiabatic -nrmgfld -mpi -hdf5
-h5double --nghost=3`, run:

```sh
python3 prepare_pulse_matrix.py inputs128
python3 run_pulse_matrix.py /absolute/path/to/bin/athena inputs128 /absolute/path/to/runs --ranks 4 --workers 3
python3 analyze_pulse_matrix.py /absolute/path/to/runs results128
```

`run_pulse_matrix.py` saves each input, stdout, stderr, `/usr/bin/time -v`
receipt, binary/input SHA-256 manifest, initial and final HDF5, and a
completion marker. `analyze_pulse_matrix.py` checks end time, positivity,
accepted Newton/FGMRES states, timestep sum, mass/energy conservation, and
cross-method physical input identity. It writes the numeric CSV, profiles,
Figure PDF/PNG, and output hashes.

For the adopted static/v1 subset, `spatial_v1/` contains the four-method
full-domain spatial comparison (PDF/PNG), raw profile CSV, provenance manifest,
and regeneration script. The script imports the manuscript pulse plot's
`fig_ax` and `axes_style` helpers without editing the paper repository.

## 512³ comparison

`inputs512/` contains the two static and two moving 512³ pulse inputs for
PLM and WENO-MZ. The accepted WOR-211 PLM input differs only in `problem_id`;
the WENO-MZ input also changes `time/xorder`. The current 10-node XD pilot uses
`xd_512_pilot_10n.sbatch`. Only after the pilot passes, submit the four independent
cases with `xd_512_production_stage.sbatch CASE 0`. Wall-time stages continue
from saved restart files. `xd_512_analysis.sbatch` checks all four final
fields and creates streaming profile CSV and summary JSON using
`analyze_512_mz.py` and the vendored WOR-211 reader
`pulse512_reference.py`. The same Python driver writes the PDF/PNG when run
without `--skip-plots` on a machine with Matplotlib.

The raw 512³ fields remain on XD; each final field is approximately 15 GB.
Do not infer a completed 512³ result from a pilot or an intermediate restart.

## Other regression checks

`inputs_small/`, `configure_logs/`, `small_test_manifest.json`, and
`small_regression_metrics.csv` record the 3-D HD/MHD, FLD, SMR/AMR, RK2/RK3,
and CT-divergence checks. `summarize_small_tests.py` regenerates the CSV from
saved HDF5 fields. `field_loop_divb_overlay.patch` is a test-only PGen change
for measuring the face-centered CT divergence; it is not in the candidate
`src/` tree.

See `AUDIT.md` for the code-path analysis, support limits, and interpretation
of the pulse error normalizations.
