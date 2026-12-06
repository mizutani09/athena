# FLD paper code freeze and coauthor handoff (2026-12-06)

## Immutable identity

The authors selected the publication fork branch
`codex/wor117-fld-paper-distribution-20261204` at full commit
`c1601bde19c4589ff4ab406f324e75686f24ef56`; its `src/` tree is
`6c12005803535e0e57a4dd1e751db847fed7482f`. **Use the commit, not a
moving branch head, to build the paper code.** The historical simulation
source, executable, input and table receipts remain attached to each run;
the distribution SHA does not replace any execution SHA. This document is a
release-preparation record, not a release tag, upstream merge or DOI.

An independent performance worker can obtain exactly this source with:

```sh
git clone https://github.com/mizutani09/athena.git athena-fld-paper
cd athena-fld-paper
git checkout --detach c1601bde19c4589ff4ab406f324e75686f24ef56
test "$(git rev-parse HEAD:src)" = 6c12005803535e0e57a4dd1e751db847fed7482f
python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -mpi --ccmd=mpicxx
make -j8
```

The exact build flags must be saved with a measured executable SHA-256.
The above is a build example, not a claim that all configurations share one
binary. Any performance edit belongs on a separate branch with a new commit
and source-tree identity. If the authors later adopt it for the paper, update
the version record and repeat only the gates affected by that source delta.

## What this source supports

The tested path is double-precision gray NR-FLD on Cartesian cubic cells,
including the conservative common-face AMR operator, bounded tangential
reconstruction, Newton--Schur coupling and native FGMRES with MG V-cycle
preconditioning. Its default failure policy is `abort`. A 12-rank tabular
EOS/opacity adaptive-AMR run on the selected source completed 30/30 strict
Newton steps, 71 ordinary FGMRES solves with all recomputed true relative
linear residuals below `1e-7`, restart 40, 300 maximum Krylov iterations,
two MG V-cycles, and zero cap/inexact accepts. Its history is byte-identical
to the first 30 cycles of the earlier plain-threshold 100-cycle control.
The matching result is an early trajectory check, not a full replay of the
historical application. [Inputs, logs and field comparison](fld_release_qualification_20261206/README.md)
are archived with the final source and executable hashes.

The older plotted first-core calculation used a **bounded-inexact** linear
true-residual acceptance cap of `1e-7` while retaining its separate strict
outer Newton criterion; its nominal FGMRES target was `2e-8`. Do not describe
the old run as having reached `2e-8` at every linear solve, or describe the
final-source `1e-7` plain-threshold control as having used an inexact cap.
The two records answer different reproducibility questions.

Final-source standard NR-FLD regression passed 9/9, selected non-FLD
regression 21/21, additional physics regression 19/19, and the PGen build
matrix 141/141. The 12-case FLD fast suite met 11 scientific gates; the
Mach-5 N64 spike-only gate missed because a 93.75 cm cell under-resolves the
narrow feature. High-resolution N2048/4096 shock evidence is in the
[error audit](https://github.com/mizutani09/athena/blob/515a81f73934c7c3c1c57fa7cc40b105081bd334/doc/fld_error_analysis_20261204/README.md). No new numerical
method or large calculation is proposed as part of this handoff.

## Paper figure and execution-source inventory

The active list below was checked against `sample701.tex` at the current
[manuscript Draft PR #16](https://github.com/mizutani09/fld-paper/pull/16)
head `0cf06ce378331defff6822c2b0127edb59501967` on 2026-12-06;
it contains 17 active PDFs. A source
**SHA-256** from a saved dirty checkout is a source-file/archive fingerprint,
not a Git commit or `src/` tree. The effective `input.used` or checkpoint
chain in the named receipt is authoritative; the repository input is a
template. All Verification tests use ideal or analytic gas and prescribed
opacity, so no external application EOS/opacity table is needed.

| Active figure(s) | Executed calculation and source identity | Input, solver and plot receipt | Final-source replay / remaining scope |
| --- | --- | --- | --- |
| `coupling_resolved.pdf` | WOR-210 cold/hot variable-step runs: Git `07a56f059cef8e60bbd9589ed574e3636e6fc353`, `src/` `746a47b858197419a21ad9662da3c6f3a92b5487`, binary `0341a06f…` | `inputs/radiation/athinput.nrfld_couple`; archived low/high `input.used`, `dt0=1e-11 s`, growth 1.05, CFL 0.003/0.3, t=1e-6 s, strict Newton. [Paper package](fld_paper_verification_20261205/README.md) | Final source's coupling fast-suite case passes; the plotted long trajectories were not regenerated on it. Hot first-step transient error is 1.284 relative to the analytic value. |
| `coupling_evolution.pdf` | Eight older fixed-step runs under `validation_couple_20261102_181207_JST`; saved source fingerprint `5b1feb3e…`, binary `f1629f36…`; a clean Git execution SHA is not established | Per-run histories and summary; `figs/wor107/PROVENANCE.md` and `SOURCE_SHA256.json` in the manuscript checkout | Final-source fast-suite coupling sweep passes. This plot is a historical convergence comparison, not a final-source run. |
| `diffusion_convergence.pdf` | `validation_diffusion_20261102_183211_JST` and November 25 extensions; older checkout `7a44d202…` is recorded as dirty, source fingerprint `5b1feb3e…`, binary `12f93d83…` for the base | `inputs/radiation/athinput.nrfld_diff` plus archived grid/dt overrides; saved summaries and `figs/wor107/PROVENANCE.md` | Final-source standard diffusion and AMR gates pass. The archived N128 left-panel point has diffusion number 0.462867 rather than nominal 0.428152; no identical full-series replay is claimed. |
| `marshak_tau03.pdf` | Old 5 cm N256 run: source fingerprint `9997fd7f…`, binary `2ea3d661…`; 7.5 cm N384 follow-up: `e52031e3…`, binary `a9426e8c…` | `inputs/radiation/athinput.nrfld_marshak`, both saved inputs, same dx and ghost-cell Robin boundary, tau=0.3. [Overlay](fld_paper_verification_20261205/README.md) | Same-condition extended domain isolates a finite-box tail effect. Final-source identical pair not rerun; native-face boundary was not used in the figure. |
| `thermal_radial.pdf` | Corrected Uniform64 and conservative AMR root32 paper run; execution `src/` `2bd2d5c6…` for AMR, later bounded-tangent `c9a01ce0…` gave the same saved fields | `inputs/radiation/athinput.nrfld_thermal_wave` and recorded inputs, Planck opacity 1e6 cm^-1, Rosseland floor 0.01 cm^-1, dx 6.25 cm, cell-average initial state. [WOR-206 receipt](wor206_amr_qualification_20261205/README.md) | **Exact physical setup replayed on final `src/`**: Uniform/AMR 101/101 strict steps each, equal saved leaf temperatures, 10 K shell front 60.75429 vs cell-averaged similarity 61.22007 cm, contrast L1 0.003402653, mass drift zero, energy drift ≤5e-15. [Full final receipt and plot data](fld_release_qualification_20261206/artifacts/thermal_wave_matched_final/README.md). |
| `streaming_profiles.pdf` | WOR-59 13-condition archive, source fingerprint `63d814eb…`, binary `8688fcc8…`; new d=50 run fingerprint `e9657e5f…`, binary `bfdd1c23…` | `inputs/radiation/athinput.nrfld_streaming_front`, per-run `input.used` and summary; `figs/wor107/PROVENANCE.md` | Final-source fast streaming case passes, full 13-case matrix not repeated. `x0+ct` is a kinematic comparator, not a general exact FLD solution. |
| `shock_tube_profiles.pdf` | Corrected N128/N1024 runs: Git `07a56f059…`, `src/` `746a47b8…`; N128 binary `dcb7a93d…`, N1024 binary `744394db…` | `inputs/radiation/athinput.nrfld_shock_tube`, saved N64/128 inputs and N1024 checkpoint input, FGMRES/MG per input, Rad-EOS N4096 reference. [Paper package](fld_paper_verification_20261205/README.md) | Final-source fast shock-tube gate passes, but the N1024 trajectory was not rerun. N1024 density/velocity/pressure/radiation L1 are 0.00908/0.00206/0.000974/0.00171. |
| `radiative_shock_mach2_n256.pdf` | Older `validation_radiative_shock_20261102_local`; dirty checkout `7a44d202…`, source fingerprint `00da9866…`, binary `9cd04831…` | `inputs/radiation/athinput.nrfld_radiative_shock_mach2`, saved HDF and semi-analytic BVP; [manuscript plot receipt](https://github.com/mizutani09/fld-paper/blob/0cf06ce378331defff6822c2b0127edb59501967/figs/wor107/PROVENANCE.md) | Final-source Mach2 fast case passes; paper N256 source differs. Shock phase and cell averaging remain part of the reference convention. |
| `radiative_shock_mach5_amr_n4096.pdf` | WOR-100 XD 348811, Git `a3e43f83847c550106eb596d2af4cdd10e06a08e`, saved source fingerprint `8efeaeb8…`, binary `325b082b…` | `inputs/radiation/athinput.nrfld_radiative_shock_mach5`, archived `input.used`, HDF, BVP and manifest; [WOR-208 audit](https://github.com/mizutani09/athena/blob/515a81f73934c7c3c1c57fa7cc40b105081bd334/doc/fld_error_analysis_20261204/README.md) | Final-source N64 smoke completes but does not resolve the spike. N4096 AMR paper run has 2.94% point-peak error and 85.72% spike-amplitude recovery; no final-source N4096 claim. |
| `pulse_profiles.pdf`, `pulse_relative_difference.pdf` | Older `validation_advection_pulse_20261103`; dirty checkout `7a44d202…`, source fingerprint `3f9ee4d0…`, binary `03714856…` | `inputs/radiation/athinput.nrfld_advect_pulse`, saved static/moving inputs and final_profiles.csv | Final-source fast static/moving pulse gate passes after the verifier counted an accepted backward retry correctly. Historical plotted data remain on their recorded source. |
| `matched_physics_weak_20261129.pdf` (Performance) | WOR-187 1/5/10/20-node XD runs; different HD/MHD and FLD builds, FLD optimized FMG predictor/FGMRES fallback; source and binary are per-job in performance kit, **not** `c1601bde1` | `tst/nrfld_validation/performance_review_20261204/figures/` CSVs and `figs/performance/PROVENANCE.md` | Marked preliminary in the manuscript kit. Performance worker must retain a separate code identity for any new timing; no final-source performance equivalence is claimed. |
| `final_spatial_distribution_15au.pdf`, `central_temperature_density.pdf` (rotating collapse) | Final segment is `protostellar-firstcore-v2` Git `577f273bddee4128d873cd7da7a4b1495b97ba8c`, solver tree `8c4a94cb1b53b0ce6a7b574371351007a98472cb`, recorded gate binary `7eba175e…`; the 75-snapshot track spans older execution segments, so one SHA does not identify all points | Final-segment archive input SHA `aad81db8…`, `configuration/protostellar_firstcore_v2.env`, restart/segment receipts, `figs/application/data/figure_manifest.json`; [manuscript configuration audit](https://github.com/mizutani09/fld-paper/blob/0cf06ce378331defff6822c2b0127edb59501967/audit/WOR192_APPLICATION_CONFIGURATION.md): c0–1780 nominal `2e-8`, restart 160/max 600/MG3, optional cap from c50; c1780–2400 restart 40/max 300/MG2, cap `1e-7`. H/He Tomida EOS and Semenov means need per-segment hash audit | Final distribution source has table-MHD build and short gates but **no full rotating 2400-cycle replay**. Figure endpoint is a first-core density candidate; exact source/binary for every plotted segment and portable inputs need deposit audit. |
| `convection_open_flux_history.pdf`, `convection_open_tau1_surface.pdf`, `convection_open_vertical_slice.pdf` | Open-bottom XD 344177 (96 km) and 344424 (48 km continuation), historical binaries SHA-256 `203a72c932d944ac510faa8ab5621b91cb438c45cbd087366dd67662e4d9b232` / `6042c75d01535e9273e532cb905d51574a0629f99680b8164b3bf93e9da28f65`; exact Git commits are not identified in this portable kit | `figs/application/data/convection_open_entropy_20261203/`; original XD inputs SHA `cce3b132…` / `9a51f6a8…`, runner, audit and input hashes in Dropbox kit `wor91_paper_open_entropy_20261203`. NATA material EOS/solar opacity SHA below, same tables; top-face reconstruction on, inflow entropy `1.6625e9`, `rad_top_alpha=0.56`, Newton `5e-6` | Final-source short same-restart solar checks passed, **not** a long rerun. Flux means 1.014868/0.869515 Fsun; no grid-converged solar atmosphere or unique explanation of the 14% difference. |

The manuscript has no active closed-box PDF. Its corrected textual result
comes from the [28-step source `07a56f059…` receipt](fld_paper_verification_20261205/README.md)
(final relative mass `+1.875e-16`, total energy `-2.521e-15`). The final
`src/` replay checks five CFL/tolerance variants and finds history maxima
`8.66e-15` in mass and `8.77e-15` in total energy; use that receipt when
claiming a final-source bound. Initial/final values, input and binary hash
are in [the replay package](fld_release_qualification_20261206/artifacts/closed_box_final/README.md).
The WOR-210 coupling, Marshak and WOR-119 shock data and figure scripts are
in [the 68-file verified package](fld_paper_verification_20261205/README.md).
Its older thermal-wave AMR adoption warning concerns the old frozen source;
the final-source conservative AMR replay above supersedes that warning.

## External assets and archive rule

| Asset used in Applications | Identified source and local SHA-256 | Public archive disposition |
| --- | --- | --- |
| Tomida H/He material EOS for both collapse families | First-core v1 `protostellar_tomida2015_material.tab`, `742a3456923d4c7056c3705accbcc793af3e0c79408a2f597a0cd9271b13ba43`; verify that rotating-run segments use the same bytes | Separate research bundle, owner/version and original generation recipe unresolved. Do not put payload in public Git or Zenodo without permission; request it from project owner and verify the hash, or publish an authorized generator and input parameters. |
| Semenov mean opacity for collapse | First-core v1 `protostellar_semenov2003_nrm_c_a.h5`, `6c42445452bca6aeca1253f31ab049b2ff107dea3601f946b4c61c93db022f94`; confirm rotating-run per-segment hash | The [Semenov project page](https://semenov.www3.mpia.de/Opacities/opacities.html) supplies its own model/code and mean-opacity data; that does **not** establish redistribution rights for this derived HDF5 file. Record conversion/interpolation, dust model and gas transition before deposit. |
| Solar NATA material EOS | Selected solar hash `f739c49977386de284acf8ffefc86cbc9df067fc37a33ed449ebf1561231f044`; the private kit's provenance note records isolated NATA source with equilibrium-photon term zeroed, `X=0.70,Y=0.28,Z=0.02`, 151 density by 166 specific-energy six-field output grid, and named conversion/generation scripts | Source hashes and recipe are recorded in the private kit, but source ownership and redistribution permission still require author confirmation. Preserve receipt; publish the generator and inputs only when authorized. |
| Solar grey opacity | Selected solar hash `cc5912dd3896c39c1ea3fde0d315dc16c136303a8c363ab58fa56b705b909aaf`; hash also matches a private RSG-named research snapshot, which does not change the solar calculation's role | Exact OPTAB layers/composition and original monochromatic inputs are unarchived in the current paper kit. Do not redistribute this table before owner/license review. [OPTAB method](https://doi.org/10.1051/0004-6361/202141076) is a methodological reference, not a verified reproduction recipe for these bytes. |

The [older external-asset review](fld_external_asset_review_20261204.md)
and [first-core collaborator instructions](../COLLABORATOR_START_HERE.md)
contain the full private-bundle checksums. Verification inputs with constant
opacity require none of the four assets. Code can be archived independently
of restricted figure data.

## Handoff and remaining author decisions

The manuscript worker should take the numerical CSVs and scripts from the
final-source [thermal-wave](fld_release_qualification_20261206/artifacts/thermal_wave_matched_final/README.md)
and [closed-box](fld_release_qualification_20261206/artifacts/closed_box_final/README.md)
receipts; preserve the existing figure execution IDs while editing TeX.
Before a standalone figure-data deposit, resolve every absolute `/mnt/d`,
`/home/.../test` and XD path in the manuscript source to a portable archive,
verify the listed hashes, and make the actual effective input and solver
settings available. The rotating-collapse segment source/binary chain and
solar table acquisition recipe are the material provenance gaps. They do not
justify changing the frozen solver source.

The authors still select the fork release name/tag/DOI, contributor credit
and license wording for external assets; the existing root `CITATION.cff`
describes upstream Athena++ v21.0 and must not be reused as citation metadata
for this fork release. [The citation/archive plan](fld_citation_release_plan_20261206.md)
and [upstream integration plan](fld_upstream_plan_20261206.md) are review
documents. No official Wiki, upstream PR, tag or release is created here.
