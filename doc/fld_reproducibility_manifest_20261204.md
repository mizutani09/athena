# FLD paper reproducibility inventory (review draft, 2026-12-04)

## 2026-12-06 performance addendum

This dated inventory preserves the earlier manuscript/source audit. For
the final-code Figure 11 and matched Table 1, use the post-merge campaign
at `tst/nrfld_validation/postmerge_performance_20261206/` instead of the
historical WOR-183 performance row below. Its execution source is
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src/` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`; the complete
performance-only artifact PR #13 was merged as
`2b34bd22424e1072c40e3ee734f3f3378bfb6172`. The campaign includes
Figure 11 PDF/SVG/PNG and plotted CSV, matched material/ideal EoS
tables, 60-run input/binary/source manifest, Slurm scripts, raw logs,
solver residual and RSS records, and paper wording. All 60 production
process launches passed their numerical and timing gates. The older
80.78% optimized nonmagnetic HD+FLD series below uses different solver
settings and is not the final Figure 11's MHD+FLD series. The exact
distinction and supplementary repeat check are documented in
`tst/nrfld_validation/postmerge_performance_20261206/efficiency_replication/README.md`.

## Identity rule

At the 2026-12-04 review point, the fork distribution candidate was integrated at
`f1c87418610f01895b12a520e75be204ae638193` (`src/` tree
`6c12005803535e0e57a4dd1e751db847fed7482f`), with the qualified
conservative-AMR default and explicit double-precision configure guard.
The earlier RSG-free review source was
`07a56f059cef8e60bbd9589ed574e3636e6fc353` (`src/` tree
`746a47b858197419a21ad9662da3c6f3a92b5487`).
The earlier integrated research source `2719d60f0` has `src/` tree
`8d9c05b3d54dde8ac16527498eef76e2e74c67fc`; the XD jobs documented
below ran on that earlier tree. The exact-source short replay for the
RSG-free tree completed on XD in jobs 355816 and 355817. Hash receipts and
history/solver comparisons are in
`wor117_xd_replay_20261204/{collapse_355816,solar_355817}/`; final HDF
physical arrays were not compared in this new replay.
Historical figures predate its guarded backward retry and Schur driver
merge. Their *execution* source and binary must be cited from the run
receipt, not replaced by the distribution SHA. `SOURCE_VERSION.md` records
the earlier source lineage. An entry with no verified execution SHA below
is incomplete, not a claim that it ran on the proposed source.

The author's manuscript checkout has per-figure `figs/wor107/PROVENANCE.md`,
`figs/wor107/SOURCE_SHA256.json`, and `figs/wor107/replot.py`. The JSON hashes
the plotted input data, not the whole solver source. Its archived files are
under the author's validation archive and are not copied into this public
code candidate. Before deposit, resolve every source path to a portable
archive location, verify its checksum, and add the execution source, binary,
effective input and runtime settings from the corresponding run receipt.
The read-only figure inventory at manuscript commit
`841248c1cfc93b49f3b64261304c11dc3a4a4484` is
`doc/wor117_figure_audit_20261204.json`: all 18 selected PDFs exist, 12 have
data-file receipts in the WOR-107 index, and the six performance/application
figures require their separate manifests and plot-data bundles. Regenerate
this inventory with `tst/nrfld_validation/audit_paper_figure_assets.py` when
the manuscript selection changes.

## Verification figures in the current manuscript draft

| Test and figure stem | Code input/template in this repository | Plot data and regeneration | Receipt still required before a standalone deposit |
| --- | --- | --- | --- |
| Gas–radiation coupling: `coupling_resolved`, `coupling_evolution`, `coupling_first_step_error` | `inputs/radiation/athinput.nrfld_couple`; archived `input.used` values vary by timestep | Coupling HSTs and summary named in `figs/wor107/SOURCE_SHA256.json`; `replot.py --only coupling` | Per-run solver source/binary and complete high/low effective inputs. |
| Diffusion convergence: `diffusion_convergence` | `inputs/radiation/athinput.nrfld_diff`; actual grid/timestep overrides in archived `input.used` | Three saved validation summaries and raw extension receipts; `replot.py --only diffusion` | Source/binary for each resolution and confirmation of the archived `N=128` diffusion-number exception. |
| Marshak wave: `marshak_tau03` | `inputs/radiation/athinput.nrfld_marshak` | `profile_final.csv` plus analytic routine; `replot.py --only marshak` | Executed source/binary, input and boundary choice; plotted run uses ghost-cell Robin, not the newer native face flux. |
| Thermal wave: `thermal_radial` | `inputs/radiation/athinput.nrfld_thermal_wave` | Uniform and AMR HDF, effective input, analytic script; `replot.py --only thermal` | Source/binary for both grids and AMR runtime settings. |
| Optically thin front: `streaming_profiles` | `inputs/radiation/athinput.nrfld_streaming_front` | HDF and saved summary/input hashes; `replot.py --only streaming` | Source/binary and exact depth/resolution overrides. |
| Coupled shock tube: `shock_tube_profiles` | `inputs/radiation/athinput.nrfld_shock_tube` | Final profiles and cell-averaged radiation-EOS reference; `replot.py --only shock-tube` | Source/binary for both FLD grids and reference provenance. |
| Radiative shocks: `radiative_shock_mach2_n256`, `radiative_shock_mach5_amr_n4096` | `inputs/radiation/athinput.nrfld_radiative_shock_mach2`, `athinput.nrfld_radiative_shock_mach5`; saved run inputs are authoritative | HDF, BVP reference and WOR-100 AMR archive; `replot.py --only radiative-shock-mach2` or `radiative-shock-mach5-amr` | Mach 5 N4096 archive/hash and source `a3e43f83847c550106eb596d2af4cdd10e06a08e` are documented in manuscript provenance; audit Mach 2 source and exact output/shift conventions separately. |
| Advected radiation pulse: `pulse_profiles`, `pulse_relative_difference` | `inputs/radiation/athinput.nrfld_advect_pulse` | Archived `final_profiles.csv`; `replot.py --only pulse` | Execution source/binary, moving/static inputs, and effective shift. |
| Static pressure equilibrium (figure currently commented) | `inputs/radiation/athinput.nrfld_static_equilibrium` | Archived final HDF, drift history and `summary.json`; `replot.py --only static-equilibrium` | Execution source/binary and effective mesh/time settings, even if the figure remains supplemental. |
| Closed-box conservation (text result) | `inputs/radiation/athinput.nrfld_closed_box` | Archived history and conservation analysis; no selected PDF in the audited TeX snapshot | Execution source/binary, effective input, initial and final mass/total-energy values, and ambient/source-term accounting. |
| Performance: `matched_physics_weak_20261129` | Per-job inputs in performance archive, not a single generic input | `tst/nrfld_validation/performance_review_20261204/figures/hdmhd_matched_weak_runs.csv`, `sample_combined_weak_runs.csv`, `plot_matched_physics.py` | Preserve each job/source/binary and the opt-in sample settings; do not label timings as measured on `2719d60f0`. |
| Strong scaling of 3D restarts (text/supplement) | Per-job collapse and convection restarts in the performance archive | `strong_scaling_runs.csv`, `plot_scaling.py` and `scaling_summary.json` in the performance figure kit | Preserve each execution source, binary, restart and rank count; the current candidate was not used for these archived timings. |

The author's figure list also contains diagnostic or presently unused PDFs,
including uniform Mach 5, static equilibrium and older performance plots.
Check the final TeX `\includegraphics` list before building figure archives.
Each selected figure archive needs the plotted CSV/FITS/HDF or reduced arrays,
a ReadMe naming files, units, data-to-panel mapping, analysis software and
source receipts. Do not submit an image alone as the underlying data.

## Applications

| Application and figure data | Execution provenance | Inputs, tables, scripts and qualification |
| --- | --- | --- |
| Non-rotating first-core v1 radial/evolution candidates | Source `ff60f8f07842acb00e7753932bcfe30867e3a66e`, `src/` tree `c4ab200383c7317a2feccc50aa9578d5cf71478d`; XD `338469/338485/338486`; binary SHA-256 `908d5def56faf5e0993526f1c709b2593eec814a2a26ffd83d4a0133b6ac0810` | `inputs/radiation/athinput.protostellar_firstcore_tabular_v1` SHA-256 `aad81db83087d27351db59ef70b9b14a68e8a2dc3e6fc164a4cb73e8d413e7e6`. EOS `742a3456923d4c7056c3705accbcc793af3e0c79408a2f597a0cd9271b13ba43`, opacity `6c42445452bca6aeca1253f31ab049b2ff107dea3601f946b4c61c93db022f94`. Figure data/outputs in `tst/nrfld_validation/collapse_paper_figures_v1/manifest.json`; regenerate with its `make_figures.py`. `COLLABORATOR_START_HERE.md` gives the asset bundle checksum and extraction instructions. |
| Current rotating table-MHD collapse draft figures | Saved `paper_amr12_v2` execution and segmentation, *not* the first-core v1 source; current manuscript `figs/application/data/figure_manifest.json` points to raw HDF and movie manifest | Saved cycle-2400 restart used for the candidate short gate. The author's `figs/application/replot.py`, `source/paper_collapse_application_figures.py` and `data/central_temperature_density.csv` give plotted reductions. Resolve every segment's source/binary/input/table receipt from the WOR-192 archive; a single replacement SHA is insufficient. |
| Current local solar convection draft figures | Historical 48 km output binary SHA-256 `3e71a12c95472a79d6368e0bb9ce173a9cf3ebfe98c97d3b5eaf53d33ebb1be5`; source differs from the unified candidate. XD jobs `352391/353026`, extraction `353389`; latest open-entropy figure may have further provenance | `inputs/radiation/athinput.wor91_solar_closed_heated_20261202` SHA-256 `f72fb435444011d19897a7fa10409a21429b1dce023dfe5a0a489bc7e2b89a7b`, plus runner overrides. EOS SHA-256 `f739c49977386de284acf8ffefc86cbc9df067fc37a33ed449ebf1561231f044`; opacity SHA-256 `cc5912dd3896c39c1ea3fde0d315dc16c136303a8c363ab58fa56b705b909aaf`. Portable derived data and `manifest.json` are in the author's 48/24 km figure kit; `scripts/plot_figures.py` regenerates figures and `scripts/extract_xd.py` requires the retained XD HDF. Reconcile the latest manuscript figure selection before deposit. |

The first-core v1 table archive is external to public Git. Verify the archive
and internal `SHA256SUMS` as instructed in `COLLABORATOR_START_HERE.md`.
For current collapse and solar tables, record owner, original source,
generation recipe or authorized download location, version, license and
SHA-256. The paths in historical XD scripts are site-specific discovery
paths, not public acquisition instructions. Do not redistribute these tables
until their terms and authorship have been checked.

## Earlier integrated research-source validation receipts (`2719d60f0`)

The existing solver merge record documents a Lis/PETSc-free MPI build,
two-rank 1D/2D/anisotropic-3D cases and native default equality, plus a
collapse-configuration build. The independent WOR-117 worktree repeated the
first two tests on source `2719d60f0`: 9/9 dimension cases and 9/9 default
cases passed. Its local MPI binary SHA-256 is
`1d1973beba51fed69d1d6de555f5634c4cf2dc8d574034e7c0ff5d00c19392b8`;
dimension/default CSV hashes are
`eac67917cf8335bda546461507959d3cde6a92ad80c89cbd17675e4306277747`
and `8addf529dcb29b2539c2bff90235ac48b5fe9455de135be817b5b60dd18ed124`.
The saved-restart XD candidate gate is
`tst/nrfld_validation/run_wor117_candidate_restart_xd.sbatch`. The job IDs,
input/restart/table/binary hashes, strict convergence, field/history
comparisons, and completion status are recorded below. The solar field
comparison is retained as a failed strict-match diagnostic. The author chose
convergence, finite positive states, conservation/physical history, and
application-level validation as the code-freeze criteria; the planned figure
recalculations will have their own execution provenance.

### XD saved-restart result: collapse, job 355763

The 64-rank, 30-cycle replay (2400–2430) completed from the same restart as
historical WOR-202 baseline job 355449. The source archive's files passed
the staged SHA-256 manifest (`837c10ced3ade301f49fc35b97cb4edcc1cbf41c8bfb0df668117f8a8000ca6d`).
Restart SHA-256 was `7acb726128736638c6bd6d1fd0e2a12e43f7b34685b6af0e257e52197e629b7e`;
input and effective input were both
`aad81db83087d27351db59ef70b9b14a68e8a2dc3e6fc164a4cb73e8d413e7e6`.
EOS/opacity hashes were the values in the first-core row above. Intel-built
binary SHA-256 was
`48441233efcf5c8686e2d7d2f5baa582e63dd7e2dd7d833f21e35a9d217f2db8`.
The exact module, environment, build and command receipts remain under
`/work/mizutaniks/wor117/publication_candidate_20261204/runs/collapse_355763/`.

All 30 Newton solves strictly converged; both baseline and candidate used
90 Newton updates, 90 FGMRES solves, 897 Krylov iterations and zero backup
triggers. Candidate worst recomputed Schur residual was `1.72304e-8` against
the configured `2e-8` target. Final physical HDF variables differed by at
most `1.215e-10` relative to their baseline field scale, and selected
physical history columns by at most `2.979e-14`. `divB_max` differed by
`2.794e-11` absolute; its `3.85%` relative difference reflects a nearly
zero diagnostic and is reported separately. No nonfinite physical fields
were found. The short-window comparison passed its stated gates. Wall times
were 459.31 s (historical baseline) and 445.79 s (candidate); this one pair
does not resolve the earlier 3–6% backup-source timing difference.

### XD saved-restart result: solar, jobs 355764 and 355768

The 56-rank 48 km replay completed 30 cycles (13842–13872) on the candidate
source. Its restart SHA-256 was
`3090b1ea7a36240786f979320cf39c75fe39ca383f09bd3fa254e74f53fac3e0`.
The baseline and candidate effective input hashes matched exactly:
`78cd34ee2670803c962a001c4d0ffef790027588412ab4cf1fb7ae6f0e53c9b6`.
The imported volume SHA-256 was
`9d3c1f0ffb391ebfa285ae5b17ab3758788b9bc464105a2c96e75f1e6bf8c8f3`;
the EOS and opacity hashes matched the solar row above. Candidate binary
SHA-256 was
`ce535ca483299e3583f4b40d5ea94f83d54c8acf9dcee6872e5bd9dc476032f8`.
The exact build, module, environment and command receipts remain under
`/work/mizutaniks/wor117/publication_candidate_20261204/runs/solar_355764/`.

All 30 Newton solves strictly converged. Both historical baseline job
355453 and candidate job 355764 used 120 Newton updates, 120 FGMRES solves,
2929 Krylov iterations and zero backup triggers. The candidate's worst
recomputed Schur residual was `9.92203e-9` against the `1e-8` target. The
final time and mesh layout matched. Physical histories agree in the selected
mass/energy/time columns at the saved precision. **The prespecified `1e-8`
final-field agreement gate did not pass:** maximum relative differences were
`1.33e-5` in velocity and `3.70e-5` in derived radiation temperature; density
and pressure differed by at most `2.95e-9` and `5.72e-9`. All examined fields
were finite. Some near-zero boundary-flux diagnostics differed in their last
printed digits; the largest all-column history relative difference was
`4.69e-6`, with `1e-15` absolute difference in that column.

Diagnostic job 355768 ran the *same historical and candidate binaries* from
the *same restart and input* for one cycle to 13843. Both used one strict
Newton solve, four FGMRES solves, 99 Krylov iterations and zero retries.
After this first cycle, density and velocity arrays were exactly equal;
relative differences were `3.41e-16` for radiation energy and `7.38e-15`
for gas temperature. The 30-cycle difference therefore grows during the
nonlinear convection evolution from a near-roundoff initial separation.
This diagnostic does not override the failed 30-cycle strict-match diagnostic.
It supports the distinction between a healthy converged solution and exact
trajectory agreement. The candidate is not described as bitwise-equivalent to
the historical solar binary. Longer solar physics/statistics checks belong
with the planned figure recalculations.

## Release assembly gate

Prepare separate software and figure-data deposits. Pin the full source
commit, source tree, build instructions, compiler and dependency versions,
effective inputs, external-table receipts, scripts and machine-readable
figure values. Review license and contributor attribution. Follow the AAS
Journals software policy for a version-specific archival DOI and a formal
software citation; follow its Data Guide for one documented data bundle per
figure when using Data behind the Figure. The fork release, immutable tag,
Zenodo deposit and actual public data upload are later author decisions.
