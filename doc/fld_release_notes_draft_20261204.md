# Draft release notes: Athena++ NR-FLD paper code

**Version name and tag: to be agreed by the authors. This is a draft, not a release.**

Source code snapshot: `07a56f059cef8e60bbd9589ed574e3636e6fc353`; `src/` tree `746a47b858197419a21ad9662da3c6f3a92b5487`. The eventual tag should point to the reviewed documentation commit on `codex/wor117-fld-paper-distribution-20261204`, with the same source tree. The preserved research lineage and contributor record are in `SOURCE_VERSION.md` and `doc/fld_contributor_provenance_20261204.md`.

This version contains gray mixed-frame NR-FLD, Newton–Schur coupling, native FGMRES+MG as the tested standard 3D solver, and the guarded backward retry (default ON, `failure_policy=abort`). Lis and PETSc are optional backends. RSG calculations, dedicated RSG pgens and RSG tables are not part of this distribution. Application EOS/opacity tables and large figure data are separate from the software source; acquisition and checksum instructions are in the user guide and paper reproducibility manifest.

Local checks on this source tree: no-external-solver MPI build, 9/9 dimension cases, 9/9 native-default equality cases, collapse and solar MPI/HDF5 build configurations, and FLD-disabled HD/MHD/Jeans smoke runs. Exact-source XD saved-restart jobs `355816` (collapse) and `355817` (solar) completed 30 cycles with strict Newton convergence, finite history data, and zero backward retries. Collapse major physical history columns agreed with the earlier integrated-source job to `6.065e-14` relative to column scale; solar history matched exactly. Final HDF field arrays have not been compared for this exact-source replay. Earlier integrated-source jobs `355763` and `355764` remain separate historical evidence.

Known limits: the earlier solar 30-cycle continuation did not reproduce an older binary's final velocity field to a provisional `1e-8` strict-match tolerance, although it converged and one-cycle fields agreed to roundoff. Long-time solar physics and all paper figures will be evaluated on the tagged source separately. A prior backup-capable collapse source showed about 3–6% more FLD time with no backup trigger; the low-level cause is unresolved. Standard MHD upstream equivalence is not asserted by the short smoke tests. This is a fork distribution candidate, not an Athena++ upstream release.

Before publication, replace this draft with reviewed authorship, software citation, tag, build prerequisites, external-data access, final job receipts and DOI links. Do not reuse Athena++ upstream's Zenodo DOI as the DOI for this fork version.
