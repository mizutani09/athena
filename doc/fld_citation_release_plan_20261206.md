# Fork citation, data and release-archive proposal

The paper software is fixed at full commit
`c1601bde19c4589ff4ab406f324e75686f24ef56` (`src/` tree
`6c12005803535e0e57a4dd1e751db847fed7482f`) on the publication fork.
No release tag, DOI or official upstream submission has been made. The root
`CITATION.cff` currently describes **Princeton Athena++ v21.0** and DOI
`10.5281/zenodo.4455880`; that DOI must not be presented as a DOI for the
FLD fork. Do not rewrite the historical upstream citation in the fixed
commit. On the eventual release metadata branch, the authors should approve
a fork-specific CFF containing at least:

```yaml
cff-version: 1.2.0
message: "Please cite this FLD software version and the Athena++ framework paper."
title: "Athena++ with gray flux-limited diffusion"
version: "<author-approved release version>"
date-released: "<actual release date>"
repository-code: "https://github.com/mizutani09/athena"
doi: "<version-specific archive DOI after deposit>"
license: "BSD-3-Clause"
authors:
  - name: "<approved contributor credits>"
references:
  - type: article
    title: "Athena++ Adaptive Mesh Refinement Framework: Design and Magnetohydrodynamic Solvers"
    doi: "10.3847/1538-4365/ab929b"
```

This is a **field checklist**, not a valid final CFF: the placeholders and
contributor order require author review, and CFF schema validation is needed
after replacement. Include the FLD paper's final bibliographic identifier
when available. The recommended manuscript citation is a version-specific
software citation containing the fork authors, title, year, version, DOI and
repository commit, alongside the Athena++ method paper and original Athena++
software citation where appropriate. Contributor wording should be checked
against [the preserved Git provenance](fld_contributor_provenance_20261204.md),
not inferred from the distribution snapshot commit's author alone.

## Two deposits

1. **Software archive.** Archive the exact Git commit (or an approved
   metadata-only descendant whose `src/` tree still equals `6c1200…`).
   Retain `LICENSE`, `SOURCE_VERSION.md`, the approved CFF, build instructions,
   sample inputs, compact tests and source SHA. Record archive SHA-256 and
   the Git object ID in release notes. A local dry archive can be made with
   `git archive --format=tar.gz --prefix=athena-fld-paper/ <approved-commit>`;
   validate extraction and a clean build before deposit. A tag can point
   to only one commit, so the authors must choose whether it names the exact
   code freeze or an approved documentation/metadata descendant. Do not
   silently substitute one for the other.
2. **Figure-data archive.** Deposit each accepted figure's numeric source
   arrays, effective input, plot script, physical units, executable/source
   hash, external-table receipt, README, and a checksum manifest. Preserve
   the historical execution source for each figure. The
   [figure inventory](fld_publication_freeze_20261206.md) names the selected
   calculations and remaining portable-path gaps. Restrict or omit any
   external table whose owner/licence has not authorized redistribution;
   give an approved acquisition/generation procedure and exact hash instead.

The locally retained first-core asset bundle is available only through the
project owner, with checksum instructions in `COLLABORATOR_START_HERE.md`.
The [Semenov project page](https://semenov.www3.mpia.de/Opacities/opacities.html)
offers original mean-opacity resources, but the derived HDF5 file's licence,
conversion and exact model parameters still need verification. The private
solar kit records the NATA material-EOS construction and hashes, but source
ownership and redistribution permission still require review. The selected
solar opacity's original generation composition/monochromatic inputs are
not yet archived. These facts are data-release tasks, not solver defects.

## Author review checklist

- Choose release title/version and whether the tag points to the exact code
  freeze or a metadata-only descendant with the same source tree.
- Confirm preferred names, contributor order and licence notices with the
  coauthors and upstream maintainers; approve the fork-specific CFF text.
- Verify the four application table hashes, original owners and permission
  to redistribute, or approve a reproducible acquisition/generation route.
- Assign the version-specific DOI only after the exact software archive is
  deposited; cite that DOI and the historical figure-data DOI(s) separately.
- Verify that the final manuscript cites each selected figure's actual
  execution source and labels preliminary performance data accurately.

Formal tag/release, public data upload, official Wiki edit and upstream PR
remain for author/coauthor approval.

## Local archive dry run

On 2026-12-06, `git archive` of the exact frozen commit produced a local
36,781,367-byte `athena-fld-paper-c1601bde.tar.gz` with SHA-256
`33fc35f4ba6d283d18b1f67c0a97f14dda17b7017596422d84b211deedd6eb28`.
It contains 2,662 tar entries. The extracted `src/` contents match the
frozen worktree byte-for-byte. Only three small **synthetic test** HDF5 EOS
files occur under `doc/fld_release_qualification_20261206/artifacts/hdf_eos_schema/`;
no application EOS/opacity payload is included. This dry archive is local at
`/home/kosuke/simulation/fld_release_archive_draft_20261206/` and has not
been published. Any metadata-only descendant or packaging edit requires a
new archive hash.

The fully extracted dry archive also configured and built successfully with
GNU `mpicxx`/GCC 15.2.0 using
`--prob=nrfld_diff_amr_interface -nrmgfld -mpi --ccmd=mpicxx` and `make -j8`.
The local executable SHA-256 is
`8e4133b9563fcec0315f17c600c93ebe866a258051774dcab2f76b4690662738`;
the build log is saved beside the local archive. This verifies package
buildability, not the portability of a binary or a new numerical result.
