athena
======
<!-- Jenkins Status Badge in Markdown (with view), unprotected, flat style -->
<!-- In general, need to be on Princeton VPN, logged into Princeton CAS, with ViewStatus access to Jenkins instance to click on unprotected Build Status Badge, but server is configured to whitelist GitHub -->
<!-- [![Jenkins Build Status](https://jenkins.princeton.edu/buildStatus/icon?job=athena/PrincetonUniversity_athena_jenkins_master)](https://jenkins.princeton.edu/job/athena/job/PrincetonUniversity_athena_jenkins_master/) -->
[![Project Status: Active – The project has reached a stable, usable state and is being actively developed.](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.11660592.svg)](https://doi.org/10.5281/zenodo.11660592)
[![codecov](https://codecov.io/gh/PrincetonUniversity/athena/branch/master/graph/badge.svg?token=ZzniY084kP)](https://codecov.io/gh/PrincetonUniversity/athena)
[![License](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.0-4baaaa.svg)](code_of_conduct.md)

<!--[![Public GitHub  issues](https://img.shields.io/github/issues/PrincetonUniversity/athena-public-version.svg)](https://github.com/PrincetonUniversity/athena-public-version/issues)
[![Public GitHub pull requests](https://img.shields.io/github/issues-pr/PrincetonUniversity/athena-public-version.svg)](https://github.com/PrincetonUniversity/athena-public-version/pulls) -->

<p align="center">
	  <img width="345" height="345" src="https://user-images.githubusercontent.com/1410981/115276281-759d8580-a108-11eb-9fc9-833480b97f95.png">
</p>

Athena++ radiation GRMHD code and adaptive mesh refinement (AMR) framework

## NR-FLD publication preparation

The author-selected gray flux-limited diffusion paper code is fixed at
`c1601bde19c4589ff4ab406f324e75686f24ef56` (`src/` tree
`6c12005803535e0e57a4dd1e751db847fed7482f`), as recorded in
[SOURCE_VERSION.md](SOURCE_VERSION.md). The
[2026-12-06 release qualification report](doc/fld_release_qualification_20261206/README.md)
records the final source tree, matched paper Verification data, regression
results, effective inputs, logs and SHA-256 receipts. The
[publication handoff](doc/fld_publication_freeze_20261206.md) lists every
active Verification and Application figure with its actual execution
provenance. The [concise Wiki draft](doc/fld_wiki_draft_20261206.md),
[upstream integration plan](doc/fld_upstream_plan_20261206.md), and
[citation/archive plan](doc/fld_citation_release_plan_20261206.md) prepare
the remaining author review. The
[code-freeze record](doc/fld_code_freeze_20261204.md) documents the earlier
source freeze and validation limits. The
[FLD user guide draft](doc/fld_user_guide_draft.md) covers building, inputs,
solver selection, supported tests, and limitations. The
[integration record](doc/fld_publication_integration_20261204.md) and
[reproducibility manifest](doc/fld_reproducibility_manifest_20261204.md)
separate the frozen distribution source from the settings that generated
existing paper figures. The handoff documents are drafts for author and
collaborator review.
The [external-asset inventory](doc/fld_external_asset_review_20261204.md)
identifies tables that need provenance and redistribution review before any
public fork release.
The [RSG-free source receipt](doc/fld_distribution_source_receipt_20261204.md)
and [pre-tag checks](doc/fld_pretag_readiness_20261204.md) identify the
distribution tree and the remaining validation steps.
The [contributor provenance draft](doc/fld_contributor_provenance_20261204.md)
links this compact snapshot to the preserved development history.
The Zenodo badge and `CITATION.cff` below describe upstream Athena++ v21;
they are not a citation or DOI for this FLD fork. The authors will provide
the fork-specific release citation and immutable tag after their review.

Please read [our contributing guidelines](./CONTRIBUTING.md) for details on how to participate.

## Citation
To cite Athena++ in your publication, please use the following BibTeX to refer to the code's [method paper](https://ui.adsabs.harvard.edu/abs/2020ApJS..249....4S/abstract):
```
@article{Stone2020,
	doi = {10.3847/1538-4365/ab929b},
	url = {https://doi.org/10.3847%2F1538-4365%2Fab929b},
	year = 2020,
	month = jun,
	publisher = {American Astronomical Society},
	volume = {249},
	number = {1},
	pages = {4},
	author = {James M. Stone and Kengo Tomida and Christopher J. White and Kyle G. Felker},
	title = {The Athena$\mathplus$$\mathplus$ Adaptive Mesh Refinement Framework: Design and Magnetohydrodynamic Solvers},
	journal = {The Astrophysical Journal Supplement Series},
}
```
Additionally, you can add a reference to `https://github.com/PrincetonUniversity/athena` in a footnote.

Finally, we have minted DOIs for each released version of Athena++ on Zenodo. This practice encourages computational reproducibility, since you can specify exactly which version of the code was used to produce the results in your publication. `10.5281/zenodo.4455879` is the DOI which cites _all_ versions of the code; it will always resolve to the latest release. Click on the Zenodo badge above to get access to BibTeX, etc. info related to these DOIs, e.g.:

```
@software{athena,
  author       = {Athena++ development team},
  title        = {PrincetonUniversity/athena: Athena++ v24.0},
  month        = jun,
  year         = 2024,
  publisher    = {Zenodo},
  version      = {24.0},
  doi          = {10.5281/zenodo.11660592},
  url          = {https://doi.org/10.5281/zenodo.11660592}
}
```
