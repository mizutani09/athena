# WOR-240 mixed-frame face-ratio experiment

This directory belongs to an independent worktree rooted at publication source
`54494e9ee31c8abf87e2a7b9429748516383dd5d` (original `src/` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`). The diagnostic compile
definition `WOR240_MIXED_FACE_SCHEME` chooses A=0, B=1, C=2. Undefined means A.
It only changes the implicit mixed-frame drift face coefficient. Production
defaults, the paper, diffusion coefficient, limiter, explicit update, cell
exchange, time integrator, and solver tolerances are untouched.

For `P=sigma_P`, `R=sigma_R`, `A(x)=(x_L+x_R)/2`,
`H(x)=2*x_L*x_R/(x_L+x_R)`, and
`G(x)=min(A(x),max(H(x),4/(3*dx)))`, the experiments use:

* A: `A(P)/G(R)` (baseline)
* B: `G(P)/G(R)`
* C: `A(P/R)` (strictly positive `R_L,R_R` only)

`src/nr_multigrid/wor240_mixed_face.hpp` is the function used by both the
Athena++ solver and the standalone diagnostic binaries. The full solver
stores the resulting face coefficient once in `mixed_drift_`; its residual,
Jacobian-vector product, and Schur coefficients use that same array.

## Rebuild

Use the same configure options for all three variants, changing only the
compile definition:

```bash
python3 configure.py --prob=nrfld_wor240_opacity_pulse --eos=adiabatic \
  -nrmgfld -hdf5 -h5double -mpi \
  --hdf5_path=/usr/lib/x86_64-linux-gnu/hdf5/openmpi \
  --cflag=-DWOR240_MIXED_FACE_SCHEME=0
make clean && make -j10
```

The build records, binary hashes, and CSV/PDF/PNG products are in `results/`.
Raw HDF5, exact input copies, command manifests, solver logs, and resource
reports are kept in `/home/kosuke/simulation/wor240_runs_20261229/`.

From the repository root, compile the face diagnostics with the same helper
and each method definition:

```bash
for s in 0 1 2; do
  for name in face_unit face_eval; do
    mpic++ -O2 -std=c++11 -I src -DWOR240_MIXED_FACE_SCHEME=$s \
      tst/nrfld_validation/wor240_mixed_face/$name.cpp \
      -o tst/nrfld_validation/wor240_mixed_face/results/${name}_$s
  done
  mpic++ -O2 -std=c++11 -I src -DWOR240_MIXED_FACE_SCHEME=$s \
    tst/nrfld_validation/wor240_mixed_face/transparent_limit.cpp \
    -o tst/nrfld_validation/wor240_mixed_face/results/transparent_$s
done
```

Run `results/face_unit_0 > results/face_0.csv` (and 1, 2) to regenerate
the unit CSV. The
`smooth_convergence.py` script calls `results/face_eval_0` (and 1, 2)
directly. Build and run `transparent_limit` similarly.

## Tests

* `face_unit.cpp`: four issue face cases and fixed-coefficient finite-difference
  Jacobian; also face symmetry, velocity reversal, zero velocity/gradient.
* `transparent_limit.cpp`: zero-Rosseland limits, without introducing floors.
* `face_eval.cpp` and `smooth_convergence.py`: 32-point Gauss–Legendre cell
  averages, independent analytic face value and continuous correction, fixed
  or variable limiter, N=32–512 and smooth/steep opacity profiles.
* `athinput.wor240`, `src/pgen/nrfld_wor240_opacity_pulse.cpp`, and
  `run_matrix.py`: matched A/B/C radiation-pulse developments, from thin to
  optically thick opacity transitions; common final physical time, nested
  resolution, CFL, block/MPI partition, and static-AMR checks.
* `analyze_evolution.py`: mass/energy integral, positivity, solver status,
  high-resolution coarse average, and profile Figures.
* `analyze_face_fields.py`: face-ratio and mixed-term curves on the same
  archived numerical state, with per-face CSV; the code unit of length is 1 cm.
* `analyze_amr.py`: active-leaf volume weighting and finest-grid averaging.
* `analyze_controls.py`: matched MeshBlock, MPI, velocity, and dt comparisons.
* `benchmark_repeats.py`: independent interleaved launches with a discarded
  warm-up; `analyze_benchmarks.py` produces medians and ranges. Peak rank RSS
  is sampled from `/proc` every 0.1 s. The `/usr/bin/time` RSS belongs to the
  MPI launcher and is not used as rank memory.
* `export_manifest.py`: per-run commands, input and binary hashes, solver
  outcomes, resource observations, and raw-data directory.

The base pulse input uses `v0=1e6 cm/s`, a low-velocity control. The
`high_v` and `high_v_stress20` presets override it to `1e8 cm/s`, still
nonrelativistic (`v/c≈0.0033`). The latter is a deliberate numerical stress
case with `sigma_P/sigma_R` varying from 1 to 20 and an opacity contrast of
1000. It is not a material opacity model. `run_matrix.py` preserves the exact
input and CLI overrides in each raw run directory. Complete physical times
are 3 code time units unless a preset explicitly changes them. `long` ends
at 30 code time units.

The MeshBlock comparison uses 8³ versus 16³ blocks with identical x spacing
and a field uniform in y/z. The solver requires both cubic blocks and cubic
physical cells; therefore the 16³ comparison doubles the transverse box
width. It tests x-face block placement with otherwise identical x physics.

The pulse PGen prescribes a stationary spatial opacity bump for a controlled
coefficient test. It is a numerical experiment, not a self-consistent material
opacity law. Its `user_out_var/lambda` field remains the parent PGen's fixed
1/3 diagnostic placeholder; do not use that output field for variable-limiter
runs. The actual FLD limiter uses the input setting and is evaluated in the
solver. Analytic face tests evaluate the limiter independently at each face.
