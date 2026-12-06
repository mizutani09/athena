# Gray NR-FLD in Athena++: user guide draft

This historical detailed guide describes the author-selected fork paper
source at full commit `c1601bde19c4589ff4ab406f324e75686f24ef56`
(`src/` tree `6c12005803535e0e57a4dd1e751db847fed7482f`). For a concise
user-facing Wiki draft use [fld_wiki_draft_20261206.md](fld_wiki_draft_20261206.md).
This is not an upstream Athena++ Wiki page or a released version. The native
solver needs no Lis or PETSc installation. Historical calculations retain
their recorded execution source.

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

NR-FLD requires double precision. The configure script rejects `-float`
combined with `-nrmgfld`; the standalone closure arithmetic test in single
precision does not qualify a full single-precision solver build or run.

That build alone is not a collapse validation. The EOS and opacity files are
separate research assets; see `COLLABORATOR_START_HERE.md` for the first-core
v1 bundle and `fld_reproducibility_manifest_20261204.md` for the paper runs.
Replace absolute paths in inputs with paths valid on the target machine.
For HDF5 EOS, the ordinary hydrodynamic loader accepts three thermodynamic
fields. NR-FLD additionally requires a fourth temperature field
`T(e/rho,rho)`; an absent field causes an explicit initialization error.

## Basic input controls

| Input in `<nrfld>` | Meaning and candidate default |
| --- | --- |
| `linear_solver` | `fgmres`; native FGMRES. `mg` selects direct MG. On the tested 3D path, FGMRES uses MG V-cycle preconditioning by default. |
| `linear_preconditioner` | `mg_vcycle` on the tested 3D FGMRES path; `jacobi` in the low-dimensional selection. Set explicitly when comparing configurations. |
| `fgmres_threshold`, `fgmres_restart`, `fgmres_max_iterations`, `fgmres_mg_vcycles` | Linear relative true-residual target and work limits. A fresh adaptive table-EOS/opacity collapse completed 100 cycles with ordinary target `1e-7`, restart `40`, maximum `300`, and two MG V-cycles. Earlier plotted collapse work used different recorded settings; consult each effective run manifest. |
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
supported. Conservative AMR is the default on supported Cartesian, cubic-cell
meshes; unsupported noncubic or curvilinear AMR is rejected. The qualification
and 12-rank checks are in `nrfld_amr_default_qualification_20261205/README.md`.
The stellar SMR and RSG problem generators are excluded from this distribution
tree. No general spherical or cylindrical FLD qualification is asserted here.

Ideal-gas constant-opacity verification is available without external
tables. Paper collapse uses a material-only tabulated H/He EOS and Semenov
Planck/Rosseland opacity; solar convection uses a material EOS and its
recorded Rosseland table. Verify the table schema, units, domain, SHA-256,
and redistribution terms before use. RSG examples and engineering extensions
are excluded from this repository snapshot. Table domain policies and file
paths must be recorded in each run manifest.

## Known limits

The paper inputs select `time/xorder=2` (PLM), which is also the Athena++
default. FLD face-state code still has a PPM path for `xorder=3`; that path
requires a build with at least three ghost zones and has not been qualified
for this paper distribution. The generic Athena++ `xorder=4` machinery is
also present, but the FLD face-state dispatch uses its PPM path for orders
above two; do not describe this as a validated fourth-order FLD method.
The separate WOR-120/122 RSG high-order/SMR research line is excluded.
Athena++ itself warns that general EOS with `xorder>2` has documented bugs.

The RSG-free source tree has passed local builds and small solver tests. The
earlier research merge's saved-restart collapse short gate passed. Its solar 30-cycle continuation
strictly converged but exceeded the provisional `1e-8` final-field matching
gate; its first-cycle fields agreed to roundoff before nonlinear differences
grew. See the reproducibility manifest for measured values.
The guarded backup was not used by the historical paper figures. In the
pre-merge same-restart collapse timing tests, backup-capable source was about
3–6% slower in FLD time even when retry count was zero; the low-level cause
is unresolved. The optional Lis/PETSc paths, novel
boundary combinations, and long-term solar thermal stationarity have
different evidence levels. See the integration and reproducibility records
before extending a physical claim.

A fresh table-EOS/opacity adaptive-AMR start can stall above a normwise
FGMRES target of `2e-8`, even with a larger restart. An independent 100-cycle
calculation on the integrated source converged with plain target `1e-7`, no
roundoff cap and no inexact-acceptance environment settings; every true linear
residual was below `1e-7` and every Newton update converged. This supports
`1e-7` for the tested input, not a universal tolerance for other table states.
See `fld_table_eos_plain_threshold_20261206/README.md` for inputs and logs.
