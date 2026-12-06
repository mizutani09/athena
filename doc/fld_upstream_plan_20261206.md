# Princeton Athena++ integration preparation

This is a review plan for [WOR-117](https://linear.app/work-on-fld/issue/WOR-117).
It does not change the paper freeze, submit a PR, edit the official Wiki, or
claim that Princeton upstream accepts the fork defaults.

## Compared revisions

| Role | Revision |
| --- | --- |
| Frozen FLD fork | `c1601bde19c4589ff4ab406f324e75686f24ef56`, `src/` `6c12005803535e0e57a4dd1e751db847fed7482f` |
| [Princeton `main`](https://github.com/PrincetonUniversity/athena/tree/1395e2f543f4368d448cb1a2cf92ba1f910e3416) fetched 2026-12-06 | `1395e2f543f4368d448cb1a2cf92ba1f910e3416` |
| Merge base | `a5fcc9dc7d1d3d11857c8ae84b1ad7c9361d6c10` |

From that base, the frozen fork changes 1,763 paths, 157 in `src/`;
Princeton `main` changes 147 paths, 90 in `src/`. Twenty-four paths overlap,
20 in `src/`. Most fork paths are test receipts, documentation, plots and
reproduction assets, not a proposed upstream patch. Among the 159 source and
build paths changed by the fork, the main groups are 43 new
`src/linear_solver` files, 9 new `src/fld` files, 21 new problem generators,
modified boundary/mesh/MG/task/hydro/EOS/output code, `configure.py` and
`Makefile.in`. `git merge-tree --write-tree --name-only` reports six textual
conflicts; the other overlaps still need behavioral review.

| Conflict | What the integration reviewer must preserve |
| --- | --- |
| `configure.py` | Princeton compiler/fp16/HDF5 options together with FLD flags and the explicit double-precision guard; test configure/build matrix. |
| `src/hydro/rsolvers/mhd/lhlld.cpp` | Upstream degeneracy handling and the fork's guard on the FLD-only face-velocity array; test ordinary MHD shock/rotor and FLD MHD. |
| `src/multigrid/multigrid_driver.cpp` | Upstream AMR memory/coefficient fixes and the conservative FLD hierarchy; check multilevel true residual and face conservation. |
| `src/outputs/athena_hdf5.cpp` | Upstream metadata/fp16/coordinate behavior and FLD output fields; check standard reader and restart compatibility. |
| `src/task_list/time_integrator.cpp` | Upstream RK stage/source scheduling and FLD force, work, advection, diagnostics and implicit stage order; check RK2/RK4/SSPRK cases and periodic conservation. |
| `src/utils/eos_table_class.cpp` | Upstream non-FLD three-field HDF5 support and FLD four/five-field temperature support with explicit error for missing temperature; check HDF5/no-HDF5 builds. |

The 18 other overlapping paths include `mesh`, `hydro`, `reconstruct`,
`outputs`, `multigrid`, task headers and generic array/configuration code.
Auto-merge is not a numerical qualification. The fork's direct non-FLD
changes have already exposed one LHLLD MHD crash, fixed in the frozen code;
that is evidence that FLD-off gates are necessary after an upstream port.

## Proposed reviewable upstream series

1. Branch from **the then-current** Princeton `main`, preserving the
   frozen fork commit. Port generic safety/build fixes and standard
   three-field HDF5 EOS compatibility first. Include focused non-FLD tests.
2. Add material EOS and opacity table contracts, then the FLD variables,
   transport, boundary coupling, Newton--Schur driver and native FGMRES/MG.
   Keep Lis/PETSc optional and absent from the default link.
3. Add the supported conservative Cartesian cubic AMR face operator,
   bounded tangential reconstruction, regrid/restart and FLD HDF5 output.
   Include the small conservation, thermal-wave and table-AMR regressions.
4. Add user-facing inputs and documentation. Consider application-specific
   collapse/solar problem generators separately from the core upstream PR;
   do not import raw restricted tables, large paper HDFs, site-specific XD
   scripts or the archived error-audit tree into upstream code review.

The exact split is negotiable with upstream maintainers; the dependency
order above allows non-FLD behavior to be reviewed before FLD integration.
No `git merge` into the paper branch should be used as the upstream patch.

## Evidence and remaining upstream gates

On the frozen source, standard NR-FLD tests passed 9/9; selected ordinary
Athena++ tests passed 21/21, additional NR radiation/diffusion/OpenMP/hydro4
tests 19/19, and the 141-configuration PGen build matrix passed. The latter
includes 61 generic generators in both precisions and 19 FLD generators in
supported double precision. An ordinary non-FLD `-float` executable builds;
`-float -nrmgfld` is rejected. A five-flux LHLLD MHD carbuncle regression
passed after guarding the FLD-only face-velocity write. Exact inputs and
logs are in [release qualification](fld_release_qualification_20261206/README.md).
The earlier fork/upstream comparison found byte-identical non-FLD Sod/Jeans
physics outputs in its scoped checks, but a MHD VTK difference up to
`9.55e-6` relative to the upstream field maximum. That difference and the
six resolved-conflict implementations need upstream-specific review; these
fork regressions do not qualify a newly rebased binary. After porting, run
Princeton's current regression suite, ordinary HD/MHD/CT, MPI/HDF5,
AMR/restart, FLD conservation and table-EOS checks before PR review.

The default native solver needs no extra linear-solver library. MPI, HDF5,
and FFTW are configuration-dependent Athena++ dependencies. Lis and PETSc
adapters are optional and have their own licenses/build conditions; review
whether to include them in the upstream series. The fork source retains
Athena++'s BSD-3-Clause `LICENSE`; externally sourced EOS/opacity tables are
separate assets and are excluded from the proposed upstream patch. Confirm
copyright/contributor credit using
[the provenance record](fld_contributor_provenance_20261204.md) before PR.
