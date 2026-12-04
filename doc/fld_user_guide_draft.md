# Gray NR-FLD in Athena++: user guide draft

This draft describes the review source at `2719d60f0` (`src/` tree
`8d9c05b3d54dde8ac16527498eef76e2e74c67fc`). It is not an upstream
Athena++ Wiki page or a released version. Check `SOURCE_VERSION.md` before
using a later commit. The native solver needs no Lis or PETSc installation.

## Build and first run

For the small diffusion example, from a clean checkout:

```sh
python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -mpi --ccmd=mpicxx
make -j8
python3 tst/nrfld_solver_poc/wor200_dimension_gate.py \
  --binary bin/athena --out /tmp/nrfld-dimension --no-lis
```

The runner uses two MPI ranks and checks 1D, 2D, and anisotropic 3D examples.
For the tabular-EOS, magnetized protostellar example, the build used for the
publication configuration is:

```sh
python3 configure.py --prob=protostellar_core_fld --coord=cartesian \
  --eos=general/eos_table -b --grav=mg -nrmgfld --flux=hlld_fld \
  --nscalars=1 -hdf5 -h5double -mpi --ccmd=mpicxx
make -j8
```

That build alone is not a collapse validation. The EOS and opacity files are
separate research assets; see `COLLABORATOR_START_HERE.md` for the first-core
v1 bundle and `fld_reproducibility_manifest_20261204.md` for the paper runs.
Replace absolute paths in inputs with paths valid on the target machine.

## Basic input controls

| Input in `<nrfld>` | Meaning and candidate default |
| --- | --- |
| `linear_solver` | `fgmres`; native FGMRES. `mg` selects direct MG. On the tested 3D path, FGMRES uses MG V-cycle preconditioning by default. |
| `linear_preconditioner` | `mg_vcycle` on the tested 3D FGMRES path; `jacobi` in the low-dimensional selection. Set explicitly when comparing configurations. |
| `fgmres_threshold`, `fgmres_restart`, `fgmres_max_iterations`, `fgmres_mg_vcycles` | Linear relative true-residual target and work limits. The published collapse settings used `2e-8`, `40`, `300`, `2`; consult the effective run manifest for each other case. |
| `nr_threshold`, `nr_max_iterations` | Newton normalized residual target and iteration limit. Specify a positive tolerance or a documented fixed-count mode for each run. |
| `nr_backward_stagnation_retry` | `true`: permit one guarded full-step backward-score retry after two consecutive Newton residual ratios at least `0.95`, or a defined gas-dominated failure. |
| `nr_backward_stagnation_ratio`, `nr_backward_stagnation_count` | `0.95`, `2`. The retry never relaxes the ordinary total-energy residual or energy positivity checks. |
| `backward_error_convergence` | `false`: do not use backward scores from the first Newton evaluation. |
| `failure_policy` | `abort`. Keep this setting for publication runs. |

The full parameter contract, including accepted legacy aliases for Schur
correction smoothing, is in `nrfld_solver_integration_20261204.md`,
`nrfld_reusable_linear_solver_20261204.html`, and
`wor202_adaptive_backward_retry_20261204.md`. The solver's *current source*
default is FGMRES. The pre-merge paper calculations explicitly selected
FGMRES+MG in their saved inputs; do not infer their effective settings from
this source default. Lis and PETSc are optional backends, not build or run
requirements for the native path.

## Qualified meshes, boundaries, and physics

The native solver's small 2-rank diffusion gate covers 1D, 2D and anisotropic
3D Cartesian layouts. The selected paper applications use 3D Cartesian AMR
collapse and a Cartesian local solar box. The test suite exercises periodic
diffusion, selected zero-gradient/outflow faces, conservative AMR interfaces,
regridding, and restart. The solar application uses its own reflective heated
lower boundary and upper radiative condition; these are problem-generator
conditions, not general FLD boundary implementations. Check a new boundary
combination with a focused conservation and restart test before citing it as
supported. The stellar SMR prototype is guarded and experimental; it is not
a production-qualified geometry. No general spherical or cylindrical FLD
qualification is asserted here. RSG calculations are outside the FLD paper.

Ideal-gas constant-opacity verification is available without external
tables. Paper collapse uses a material-only tabulated H/He EOS and Semenov
Planck/Rosseland opacity; solar convection uses a material EOS and its
recorded Rosseland table. Verify the table schema, units, domain, SHA-256,
and redistribution terms before use. The RSG examples and engineering
extensions under `data/` are excluded from the paper and its reproduction
package. Table domain
policies and file paths must be recorded in each run manifest.

## Known limits

The source merge has passed local builds and small solver tests, and its
saved-restart collapse short gate passed. The solar 30-cycle continuation
strictly converged but exceeded the provisional `1e-8` final-field matching
gate; its first-cycle fields agreed to roundoff before nonlinear differences
grew. See the reproducibility manifest for measured values.
The guarded backup was not used by the historical paper figures. In the
pre-merge same-restart collapse timing tests, backup-capable source was about
3–6% slower in FLD time even when retry count was zero; the low-level cause
is unresolved. The optional Lis/PETSc paths, stellar SMR prototype, novel
boundary combinations, and long-term solar thermal stationarity have
different evidence levels. See the integration and reproducibility records
before extending a physical claim.
