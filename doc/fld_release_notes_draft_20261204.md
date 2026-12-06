# Draft release notes: Athena++ NR-FLD paper code

**Version name and tag: to be agreed by the authors. This is a draft, not a release.**

Author-selected code baseline: full commit `c1601bde19c4589ff4ab406f324e75686f24ef56` on `codex/wor117-fld-paper-distribution-20261204`; `src/` tree `6c12005803535e0e57a4dd1e751db847fed7482f`. The eventual tag target and release metadata require author review; if a metadata-only descendant is chosen, its `src/` tree must remain this value. The earlier RSG-free freeze was `07a56f059cef8e60bbd9589ed574e3636e6fc353` (`src/` tree `746a47b858197419a21ad9662da3c6f3a92b5487`). Preserved lineage and contributor records are in `SOURCE_VERSION.md`, `doc/fld_contributor_provenance_20261204.md`, and `doc/fld_publication_freeze_20261206.md`.

This version contains gray mixed-frame NR-FLD, Newton–Schur coupling, native FGMRES+MG as the tested standard 3D solver, and the guarded backward retry (default ON, `failure_policy=abort`). Lis and PETSc are optional backends. RSG calculations, dedicated RSG pgens and RSG tables are not part of this distribution. Application EOS/opacity tables and large figure data are separate from the software source; acquisition and checksum instructions are in the user guide and paper reproducibility manifest.

Release-preparation compatibility fixes guard the FLD-only face-velocity array
in non-FLD LHLLD MHD, preserve ordinary non-FLD single-precision builds, and
read legacy three-field HDF5 EOS tables for hydrodynamics. FLD tables require
the temperature field and fail explicitly at initialization when it is
absent. These fixes do not change the qualified double-precision FLD
numerical operator.

The final source tree passed all 9 standard NR-FLD regression tests, including the MPI/HDF5 opacity test and single-precision closure-header probe. Selected non-FLD regression checks passed 21/21 after documented compatibility and local dependency fixes; another 19 radiation/diffusion/OpenMP/hydro4 tests passed. The all-PGen matrix passed 141/141 configure/build checks. A full single-precision NR-FLD build is unqualified and rejected at configuration; ordinary non-FLD single-precision builds remain available.

A 100-cycle, 12-rank table-EOS/opacity adaptive-AMR calculation passed on the earlier default-on source with ordinary FGMRES target `1e-7`, restart 40, no roundoff cap, and converged Newton steps throughout; the final source replayed its first 30 cycles with byte-identical history and equal saved fields. The matched final-source Uniform/AMR thermal-wave pair and its cell-average reference are ready for the paper. The 12-case fast suite passed 11 science gates; its Mach-5 N64 spike gate is limited by its 93.75 cm cell width, while the high-resolution shock evidence is archived separately.

The earlier exact-source XD saved-restart jobs `355816` (collapse) and `355817` (solar) completed 30 cycles with strict Newton convergence, finite history data, and zero backward retries on the RSG-free freeze source. These XD jobs are historical cross-source evidence, not executions of the current source tree. Current-source physical regression results and receipts are recorded in the release qualification report.

Known limits: the earlier solar 30-cycle continuation did not reproduce an older binary's final velocity field to a provisional `1e-8` strict-match tolerance, although it converged and one-cycle fields agreed to roundoff. Historical paper figures retain their own execution SHA; they are not claimed to have been rerun on this fixed source. A prior backup-capable collapse source showed about 3–6% more FLD time with no backup trigger; the low-level cause is unresolved. Standard MHD upstream equivalence is not asserted by the short smoke tests. This is a fork code freeze, not an Athena++ upstream release.

Before publication, replace this draft with reviewed authorship, software citation, tag, build prerequisites, external-data access, final job receipts and DOI links. Do not reuse Athena++ upstream's Zenodo DOI as the DOI for this fork version.
