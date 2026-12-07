# FLD publication source: upstream integration readiness (2026-12-02)

## Reference points

| Role | Git reference | Commit |
| --- | --- | --- |
| Publication application review branch | `codex/wor114-paper-integration-clean-20261130` | See `SOURCE_VERSION.md` and branch HEAD |
| Princeton upstream fetched for this audit | `upstream/main` | `1395e2f543f4368d448cb1a2cf92ba1f910e3416` |
| Fork's public default branch fetched for this audit | `origin/master` | `053bc738d5c85dac717326b4338b34c7db4e715d` |
| Upstream/local common ancestor | `git merge-base HEAD upstream/main` | `a5fcc9dc7d1d3d11857c8ae84b1ad7c9361d6c10` |

The application review branch is deliberately kept on its tested ancestry.
No merge into Princeton upstream, the fork's `master`, or `upstream/main`
was attempted. The fork branch can be pushed without changing those branches.

## Difference and conflict inventory

Relative to the common ancestor, the application branch changes 863 paths
(120 in `src/`), while current upstream changes 147 paths (90 in `src/`).
Twenty-three paths changed on both sides (20 in `src/`). This count includes
test evidence, inputs, and documentation in the application branch; it is
**not** a proposal to submit all of them to upstream. The comparison uses
`git diff --name-only <base> HEAD`, `git diff --name-only <base> upstream/main`,
and `git merge-tree --write-tree --name-only HEAD upstream/main`.

The dry merge still finds six text conflicts. The upstream-style HDF5-only
function declarations are now identical on both sides, and the local EOS
reader is guarded in the same way. The EOS source file still conflicts because
the FLD table needs five fields while upstream uses three. All six conflicts
need explicit resolution on a future integration branch; a mechanically clean
file is not automatically physically correct.

| Path | Upstream change | Resolution and test required |
| --- | --- | --- |
| `configure.py` | Additional compiler presets, fp16/HDF5 configuration | Retain finite-safe FLD SIMD presets and all upstream compilers; compare generated flags for GNU, Intel, MPI, HDF5, and no HDF5. |
| `src/hydro/rsolvers/mhd/lhlld.cpp` | HLLD/LHLLD degeneracy branch revision | Reconcile wave-speed branches with FLD face velocity; run MHD shock/rotor and rotating table-MHD collapse checks. |
| `src/multigrid/multigrid_driver.cpp` | Upstream AMR multigrid memory fix and coefficient restriction changes | Port the memory fix through the FLD `MGOctet`/coefficient layout. Check AMR coarse/fine conservation, true residual, restart and multi-rank behavior. |
| `src/outputs/athena_hdf5.cpp` | Optional mesh metadata, fp16 support, coordinate-buffer fix | Preserve full-width zero-padded Coordinates and upstream optional metadata semantics. Check existing Athena HDF5 reader, selected FLD output and restart interoperability. |
| `src/task_list/time_integrator.cpp` | RK source stage-time and SSPRK(5,4) register fixes | Integrate both upstream source-term calls and FLD explicit source term/diagnostics at the correct stage. Test RK4/SSPRK(5,4), HD/MHD and FLD energy balance. |
| `src/utils/eos_table_class.cpp` | Guard HDF5 calls and localize EOS field names | The guard and declaration scope are aligned; the five FLD fields must be retained when resolving the remaining three-versus-five-field conflict. Both HDF5 and no-HDF5 builds passed locally. |

The other 17 overlapping paths auto-merge textually, but still need review.
In particular, mesh/refinement, hydro flux, multigrid, reconstruction, output
and task-list behavior affect physical results. An auto-merge should first be
built and run through application and regression gates in an isolated branch.

## Proposed sequence for a later upstream contribution

1. Start a separate branch from the then-current Princeton `main`; keep this
   reviewed application branch and the historical execution source immutable.
2. Extract small functional commits in dependency order: generic bug fixes
   and compiler support; EOS/opacity tables; FLD transport and solvers; AMR
   conservation and multigrid; restart/output; then application PGen and
   tests. Move large raw evidence, machine-specific runners, and table files
   to reproducibility assets rather than an upstream code patch.
3. Resolve the five conflicts above by behavior, not by taking one entire
   side. For each patch, document its switch/default, input contract, and
   supported configurations, and verify HD/MHD builds before FLD gates.
4. Run the selected 3D collapse and 48 km convection short comparisons,
   true-residual/conservation checks, and sample scaling only for code that
   will actually be submitted. Do not assign existing WOR-187 timings to a
   newly rebased binary.

This is preparation for a future proposal. No upstream PR or official
publication tag is created by this audit.
