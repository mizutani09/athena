# Gray flux-limited diffusion (NR-FLD)

This page describes the Athena++ FLD paper source at commit
`c1601bde19c4589ff4ab406f324e75686f24ef56` (`src/` tree
`6c12005803535e0e57a4dd1e751db847fed7482f`). It is prepared for a
future Athena++ Wiki contribution; it is not yet an upstream Wiki page.

## Build and run

Use a C++11 compiler and double precision. MPI and HDF5 are needed for the
corresponding parallel and HDF5-output runs; the native FGMRES/MG solver does
not require Lis or PETSc. From a clean checkout:

```sh
python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -mpi --ccmd=mpicxx
make -j8
mkdir -p run
mpirun -np 2 bin/athena -i inputs/radiation/athinput.nrfld_diff_amr_interface -d run time/nlim=6
```

The example is a periodic, variable-opacity diffusion test with a one-level
Cartesian AMR interface. `inputs/radiation/athinput.nrfld_closed_box` is a
small coupled periodic conservation example. Compile each example with its
corresponding `--prob=` name. Add `-hdf5 -h5double` if HDF5 output is needed,
and use a compiler wrapper that provides HDF5 headers and libraries. Record
`git rev-parse HEAD`, `git rev-parse HEAD:src`, the configure command,
`sha256sum bin/athena` and the effective input for a reproducible run.

## Input sections

`<hydro>` sets physical-to-code units and gas EOS parameters. `<fld>` selects
matter–radiation coupling, diffusion/transport, radiation force and opacity.
`<nrfld>` sets the nonlinear, linear and multigrid solvers and each radiation
boundary. Follow a supplied input as a complete example; changing one flag
can change the solved physical problem.

For constant opacity, set `<fld>/const_opacity` in `cm^2 g^-1`, as in the
diffusion example. For a table, the tested configuration uses
`use_opacity_table=true`, `opacity_table_file`,
`opacity_table_file_type=hdf5`, `opacity_table_axis=trho`, and a recorded
domain policy. Specify units and check whether the Planck and Rosseland
datasets are linear or `log10`. The first-core table input uses both format
keys as `log10` and `opacity_table_domain_policy=clamp`. A clamped lookup is
a physical/numerical choice to document, not a substitute for covering the
states reached by the run.

The tabular material EOS example uses `--eos=general/eos_table` and
`<hydro>/eos_file_name`, `eos_file_type`, units and ratio settings. HDF5 EOS
tables for FLD need at least four thermodynamic fields, including
`T(e/rho,rho)`; legacy three-field tables remain usable for ordinary
non-FLD hydro. An FLD run with a missing temperature field fails at startup.
The paper's Tomida, Semenov and solar tables are separate assets with
independent provenance; they are not bundled with this source checkout.

## Solver settings

The native 3D path uses `linear_solver=fgmres` with MG V-cycle
preconditioning. When omitted, the source uses a true-relative-residual
target `1e-8`, restart 20, at most 200 iterations and one MG V-cycle;
these are defaults, not guaranteed settings for any historical run. The
tested tabular-EOS adaptive example instead specifies:

```ini
<nrfld>
linear_solver = fgmres
fgmres_threshold = 1e-7
fgmres_restart = 40
fgmres_max_iterations = 300
fgmres_mg_vcycles = 2
nr_threshold = 1e-5
failure_policy = abort
```

Keep the complete supplied MG and Newton settings for that example; this
snippet shows the parameters most likely to be tuned. The `1e-7` target is
an **ordinary true-relative-residual threshold** for the tested table state.
It was reached without a roundoff cap or bounded-inexact acceptance. Other
physics and meshes may need different thresholds. Larger restart width can
alleviate Krylov subspace stagnation but increases storage and
orthogonalization cost; it does not cure nonlinear Newton failure or invalid
table/ghost states. Keep `failure_policy=abort` while qualifying a new case.
The historical plotted collapse used a separately recorded bounded-inexact
acceptance cap and should not be inferred from this example.

When convergence fails, first inspect the final accepted Newton status,
recomputed FGMRES true residual, iteration count, positivity/floor messages,
table-domain diagnostics and ghost/boundary opacity. Verify the effective
input, units, HDF5 schema, cell optical depth and timestep. Reduce the
timestep for transient accuracy or to test nonlinear sensitivity; increase
the restart and iteration budget only when the linear residual is the actual
stagnation. A converged implicit solve alone does not establish temporal
accuracy.

## AMR and boundaries

The conservative common-face AMR operator and bounded tangential
reconstruction are the default on supported Cartesian cubic-cell layouts.
The selected 3D thermal-wave Uniform/AMR matched-grid check and the
table-EOS adaptive case are documented in the
[release qualification](fld_release_qualification_20261206/README.md).
Non-cubic or curvilinear AMR interfaces are not qualified. Do not select the
legacy interface override for a conservative AMR production claim.

Set gas boundaries in `<mesh>` and the corresponding radiation conditions
in `<nrfld>`. Periodic faces and the supplied test-specific user/outflow
boundaries have scoped checks. A user boundary callback must supply
physically consistent radiation state and opacity in ghost cells before the
implicit solve. The Marshak example uses its recorded ghost-cell Robin
condition; solar top/bottom treatments belong to its problem generator and
are not a generic boundary recipe. For a new boundary combination, check
one-step flux/energy balance and restart before long runs.

## Scope

The current publication path is double precision, Cartesian and gray.
`-float -nrmgfld` is rejected by `configure.py`; non-FLD single precision is
still supported. The paper configurations use PLM (`time/xorder=2`). A
generic higher-order Athena++ setting does not qualify higher-order FLD.
Grey FLD does not resolve frequency dependence or sharply directed
free-streaming radiation. New EOS/opacity tables, geometry, boundaries or
AMR topology require a focused validation in their own physical regime.
