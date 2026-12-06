# NR-FLD fork release qualification (2026-12-06)

The full regression receipt below qualifies `src/` tree `6c120058...`.
The later paper performance source is PR #12 commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src/` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`, which hoists three
interface-mode checks without changing the algorithm or defaults. Its
targeted numerical gates and 60 validated performance executions are
recorded in [the post-merge campaign](../../tst/nrfld_validation/postmerge_performance_20261206/README.md).
The older full-suite results are not relabeled as executions of the
later `src/` tree. Neither record is a Princeton upstream change.

## Candidate identity and scope

The release-preparation integration is on
`codex/wor117-fld-paper-distribution-20261204`. Its qualified numerical
source tree is `6c12005803535e0e57a4dd1e751db847fed7482f`. It includes
PR #9's thermal-wave ghost-opacity fix, PR #10's bounded tangential AMR
reconstruction, and the conservative common-face AMR operator as the default
on supported Cartesian cubic meshes. The publication fork and Princeton
upstream are distinct; this work did not change upstream.

Relative to the first default-on source tree `4cf09699fae97b59dc11dfa9455789a5e0ea4103`,
the later `src/` edits make an optional FLD diagnostic time window
representable, preserve non-FLD single-precision builds, guard an MHD LHLLD
face-velocity write, and restore three-field HDF5 EOS compatibility. The
double-precision FLD numerical operator and stopping rules are unchanged.
The configuration script now rejects `-float -nrmgfld`: a complete
single-precision FLD build exposed type mismatches across FLD, Multigrid and
the FLD Riemann solver, and no single-precision solver accuracy qualification
exists. Ordinary non-FLD `-float` builds and double-precision FLD
configurations are supported. The corrected standard PGen compilation matrix
passed all 141 configure/build checks.

The existing optional FGMRES roundoff cap and precision-floor controls remain
default OFF for historical reproduction. No new cap, precision fallback, or
solver acceptance path was added. The recommended table-EOS example uses
ordinary `fgmres_threshold=1e-7`, restart 40, maximum 300 iterations and two
MG V-cycles. `failure_policy=abort` remains the solver default.

The detailed numerical-error mechanism and figure comparisons for WOR-205,
206, 207, 208, 119 and 209 remain in the separately versioned
[verification/application error audit](https://github.com/mizutani09/athena/blob/515a81f73934c7c3c1c57fa7cc40b105081bd334/doc/fld_error_analysis_20261204/README.md).
That 60 MB evidence tree preserves the original experimental provenance; this
release record links to it without copying the raw audit into the source
distribution. Its validator rechecked 330 artifact hashes with zero failures
on 2026-12-06. Paper-ready verification data are archived separately below.

## Completed numerical checks

| Gate | Result | Evidence |
| --- | --- | --- |
| Standard `nrmgfld` regression on final `src/` tree `6c1200...` | **9/9 PASS** after updating the standalone single-precision closure-header probe to respect the full-solver precision guard | [Full regression log](artifacts/regression/nrmgfld_final_9.log.gz) |
| Corrected closed-box conservation on final `src/` tree `6c1200...` | Five tolerance/CFL controls PASS; maximum relative mass drift `8.66e-15`, total-energy drift `8.77e-15`. All five case summaries are exactly equal to the predecessor source | [Inputs, logs, histories, plots and hashes](artifacts/closed_box_final/README.md) |
| 3D thermal wave point-initialized control on final `src/` tree `6c1200...` | Four uniform/AMR cases PASS; 101/101 strict Newton steps in each high-resolution pair. At `dx=6.25 cm`, both give point-sampled-reference contrast L1 `0.00868229809`; mass drift zero, energy drifts `7.19e-15` and `6.20e-16`. All 92 saved HDF files and 828 datasets match the predecessor source numerically | [Control receipt](artifacts/thermal_wave_final/README.md), [replay comparison](thermal_replay_results.json), [script](analyze_thermal_replay.py) |
| Paper-ready 3D thermal wave with cell-average initialization and reference on final source | Uniform 64 and AMR root 32 at the same `dx=6.25 cm` each complete 101/101 strict Newton steps. Their 10 K shell front is `60.75429 cm` versus the projected similarity reference `61.22007 cm`; both give contrast L1 `0.003402653`. Mass drift is zero, energy drift is `+4.97e-15` and `-2.24e-15`; AMR and uniform saved leaf temperatures agree | [Full matched receipt, plots and hashes](artifacts/thermal_wave_matched_final/README.md), [analysis script](analyze_thermal_matched.py), [comparison to the earlier paper diagnostic](thermal_paper_archive_comparison.json) |
| Fresh table-EOS/opacity adaptive AMR on pre-diagnostic source | 100/100 physical Newton updates, 256 ordinary FGMRES solves with true relative residual at most `9.94470e-8`; no cap or inexact acceptance | [Plain-threshold report](../fld_table_eos_plain_threshold_20261206/README.md) |
| Predecessor-source table-EOS/opacity adaptive AMR, `src/` tree `8d9263...` | **30/30 Newton steps**, 71 FGMRES solves, all ordinary true residuals at most `9.94470e-8`; no nonstandard acceptance. The full-precision history is byte-identical to the earlier control, and every saved HDF numeric array is equal | [Replay results](table_replay_results.json), [input/log/field/hash receipt](artifacts/table_exact_30cycle/), [comparison script](analyze_table_replay.py) |
| Final-source table-EOS/opacity adaptive AMR, `src/` tree `6c1200...` | **30/30 Newton steps**, 71 FGMRES solves, maximum true relative residual `9.94470e-8` at ordinary target `1e-7`, no nonstandard acceptance. The full-precision history is byte-identical to the plain-threshold control and all 10 final-field datasets are numerically equal | [Final replay results](table_final_replay_results.json), [input/log/field/hash receipt](artifacts/table_final_30cycle/), [comparison script](analyze_table_replay.py) |
| GNU MPI+OpenMP double-precision diffusion | Two MPI ranks, 40 cycles, 1 versus 2 OpenMP threads: both complete, full histories byte-identical and all initial/final HDF numeric arrays equal | [Thread comparison](omp_diffusion_results.json), [input/log/output receipt](artifacts/omp_diffusion/), [script](analyze_omp_diffusion.py) |
| Archived paper-ready coupling, Marshak, shock-tube and closed-box figure data | 68/68 archived-file SHA-256 checks match the original PR #8 package | [Verification package](../fld_paper_verification_20261205/README.md) |
| Legacy and FLD HDF5 EOS schema | Standard three-field non-FLD EOS test PASS; four- and five-field FLD initialization PASS; three-field FLD table fails early with a specific missing-temperature message | [Synthetic input, logs, and SHA-256 receipt](artifacts/hdf_eos_schema/README.md) |
| Non-FLD LHLLD MHD carbuncle | The source crash was localized to a write into an unallocated FLD-only face-velocity array; the corrected debug case completed 769 cycles and the full five-flux standard regression passed 1/1 | [Backtrace, reproducer and corrected run](artifacts/lhlld_crash_fix/README.md) |
| Standard non-FLD regression recovery | **21/21 PASS** after HDF5 compiler adjustment and EOS compatibility (3), local FFTW headers (2), LHLLD guard (1), and PGen matrix correction (1). The PGen test compiled 141 configurations: 61 generic generators in both precisions and 19 FLD generators in supported double precision | [Full compressed logs and hashes](artifacts/regression/README.md) |
| Additional standard radiation, diffusion, OpenMP and fourth-order hydro regression | **19/19 PASS**, including NR radiation 3/3, implicit radiation 3/3, diffusion 10/10, OpenMP 1/1 and fourth-order hydro 2/2 | [Full regression log](artifacts/regression/standard_extra_19.log.gz) |
| Advected radiation pulse on the immediately preceding source | **PASS** after counting a guarded backward retry as the final status of its physical step: static 1729/1729 and moving 1778/1778 strict accepted updates; no relaxed accepts | Local `fld_release_full_validation_20261206/final_source/advection_pulse/summary.json`, effective inputs and solver logs |
| Mach-2/Mach-5 radiative shock fast smoke test | Both N64 runs complete. Mach-2 meets all profile and spike checks; Mach-5 bulk L1 agrees within 1.4%, but its 93.75 cm cell width cannot resolve the temperature spike and fails the spike-only acceptance gate (20.0% peak error, 2.54% spike-amplitude recovery) | Local `fld_release_full_validation_20261206/final_source/radiative_shock/summary.json`; higher-resolution historical evidence in the error audit |
| 12-case NR-FLD fast validation suite | **11/12 scientific PASS**. The only accuracy gap is the known N64 Mach-5 spike resolution; all jobs terminate cleanly. Static equilibrium and corrected shock tube pass. Harness retry accounting and process monitoring have been fixed | [Suite status and 256 compressed receipts](artifacts/fast_suite/README.md) |

The matched thermal-wave AMR high-resolution case has 56 coarse and 64
refined MeshBlocks, versus 512 uniform MeshBlocks at the same finest spacing.
The AMR–uniform comparison in the saved HDF fields is zero to file precision,
including coarse cells adjacent to refinement. This does not assert bitwise
equality of internal double-precision states. The old paper diagnostic and
the final-source matched run have exactly equal initial HDF datasets and
uniform final datasets; the AMR final user field differs by at most
`1.923e-16`, a floating-point rounding effect.

The continuous pointwise 10 K similarity front is `55.48039 cm`. That is a
different observable from the numerical *shell-interpolated* 10 K front.
Cell projection and radial shell averaging move the similarity reference
crossing to `61.22007 cm`; the measured shell front is `60.75429 cm`, or
`0.46577 cm` inside that projected reference. The cell-average reference
reduces the final contrast L1 from a point-sampled comparison's `0.03262`
to `0.00340265` for the same numerical field. The matched initializer and
7-point reference quadrature reproduce the earlier paper diagnostic metrics
exactly. No opacity floor or other physical parameter was changed.
The AMR adoption blocker stated in the immutable 2026-12-05 paper-data
package applies to its older frozen source. The final-source run above
resolves that blocker; the earlier package and its 68-file hash manifest are
retained unchanged as historical provenance.

The 100-cycle table-EOS run used `src/` tree `4cf09699fae97b59dc11dfa9455789a5e0ea4103`
and binary SHA-256 `61f4ade67c927357e5278cee37e075df5ee220528fb61406787a0fa20d976891`.
The 12-rank current-source replay was built from commit `1c8f8d0ec29dbf18f0c02ad544a7b05a477fc407`
with `src/` tree `8d9263016c7ecd864e4f7e382c1e2e5dd1dc4c29` and binary SHA-256
`995c5326a3ddb40f9e79512765684944b160c567d7c74e09a21d069954febbcf`.
The effective input is archived. Its 30 physical cycles ended at code time
`830.21926841049356`, with 120 MeshBlocks (56 created), maximum Newton
`final_max=9.78406195838232e-6` against `1e-5`, and zero opacity lookup
diagnostics. This direct reproduction establishes that the diagnostic-only
source change did not perturb this table-EOS trajectory through cycle 30.
The earlier cap comparison remains in the linked plain-threshold report.
The final `src/` tree `6c1200...` and binary SHA-256
`b39b1ad48d495c5e2a00c9ec395911d3daf9f1d04b61a6f6765f7b0d3184234c`
repeated the same 12-rank input. Its 30-step history is byte-identical to
the original plain-threshold control, all 10 saved final-field datasets are
equal, and its 71 true FGMRES residuals meet `1e-7` with zero cap or
inexact acceptance. This establishes final-source reproduction of the
observed early adaptive table-EOS trajectory.
The MPI+OpenMP diffusion binary SHA-256 was
`e719f9caa30652930a75c9d58f0173e19525b88b52f0b3ad7a68b6b2860e68af`.
Its two thread-count runs used the same exact input and binary; their runtime
logs differ in timing, while scientific history and HDF arrays agree.

## Publication use and code limits

The intended default double-precision, Cartesian, cubic-cell NR-FLD path uses
the conservative common-face AMR operator and bounded tangential
reconstruction. For the tested table-EOS/opacity adaptive case, the practical
linear settings are native FGMRES with MG V-cycle preconditioning,
`fgmres_threshold=1e-7`, restart width 40, at most 300 iterations and two
MG V-cycles. The ordinary outer Newton criterion and `failure_policy=abort`
remain in force. The optional roundoff cap and precision-floor controls are
not needed for that case and remain default OFF.

Full single-precision NR-FLD is not qualified and configuration rejects it.
The single-precision closure-header probe checks only the local analytic
closure functions. The standard non-FLD single-precision Athena++ build is
retained. Extended HDF5 EOS tables must contain `T(e/rho,rho)` for FLD; a
legacy three-field table is valid for standard hydro, where only the first
three thermodynamic fields are needed. The solver differentiates the
temperature interpolant for its Jacobian, so a separately stored fifth HDF5
derivative field is not part of this schema.

Non-Cartesian, non-cubic AMR interfaces, problem-specific boundary closures,
and different EOS/opacity tables need their own scoped validation. The grey
FLD closure cannot model multi-frequency transport or sharply directed
free-streaming radiation. These physical model limits are separate from
the implementation defects fixed above. The selected paper figures retain
their original execution-source and binary receipts.

## Error-analysis issue disposition

The [separate full audit](https://github.com/mizutani09/athena/blob/515a81f73934c7c3c1c57fa7cc40b105081bd334/doc/fld_error_analysis_20261204/README.md)
provides each issue's controls, plots, source SHA, logs, rejected hypotheses,
remaining uncertainty, user cautions, paper wording and code-impact judgment.
Its calculations ran on their recorded earlier sources; the final-source
qualification above does not rewrite that provenance.

| Issue | Mechanism and release disposition |
| --- | --- |
| [WOR-205](https://linear.app/work-on-fld/issue/WOR-205) | Historical `SEND_FLDADV` task ordering caused non-cancelling periodic mass flux. The corrected schedule and final-source replay conserve mass and total energy to roundoff. No further solver change is needed. |
| [WOR-206](https://linear.app/work-on-fld/issue/WOR-206) | Initial and reference cell projection, the 10 K front convention, Rosseland floor and finite exchange were separated by controls. The matched final-source Uniform/AMR pair above is the paper candidate; it retains the specified `0.01 cm^-1` floor. |
| [WOR-207](https://linear.app/work-on-fld/issue/WOR-207) | The saved 13-condition streaming study and discrete operator explain the front delay and widening; one N128, `C=0.05` control attributes 1.43 cm of delay to the lagged limiter. `x0+ct` is a kinematic comparator, not a general exact FLD solution. No release source fix follows from this test. |
| [WOR-208](https://linear.app/work-on-fld/issue/WOR-208) | Conserved-state cell averaging and shock subcell phase account for much of the Mach-5 temperature-spike discrepancy. The remaining few-kelvin share between shock capture and reference assumptions is bounded, not uniquely assigned. The N64 fast-suite spike gap is a resolution check, not a solver failure. |
| [WOR-119](https://linear.app/work-on-fld/issue/WOR-119) | The corrected full-layout N1024 shock tube removes the archived pre-shock velocity depression and reduces the local velocity discrepancy by 87.4%. The paper-ready N64/128/1024 comparison is retained with its own execution SHA; no further large run is required. |
| [WOR-209](https://linear.app/work-on-fld/issue/WOR-209) | Same-restart top-face opacity controls remove the first-stage 96/48 km flux contrast; evolved-state feedback partly offsets the direct face-rule effect over 10 s. Long-term convection and lower-boundary shares remain outside the paper-code release claim. |
| [WOR-204](https://linear.app/work-on-fld/issue/WOR-204) | Wider FGMRES restart resolves subspace stagnation in the tested cases, but cannot cure strong nonlinear acceptance, hard cold-radiation floors or lagged thin-front coefficients. The final-source table-AMR replay meets ordinary `1e-7` with restart 40 and no cap. |

## Remaining release gates

The code-side release regression is complete: final-source NR-FLD 9/9,
selected standard non-FLD 21/21 after the documented compatibility and host
dependency fixes, additional standard physics 19/19, and the 141-configuration
PGen matrix 1/1. The 12-case FLD fast validation suite finished with 11 passes
and the known N64 Mach-5 spike accuracy gap documented above. Initial
standard results found
an unallocated FLD face-velocity write in non-FLD LHLLD MHD, now fixed and
reproduced in the 769-cycle carbuncle control. The initial HDF5 failures
required this host's parallel-HDF5 compiler wrapper; a separate legacy EOS
schema issue was fixed and its standard test passed. Two FFTW gravity tests
passed after the missing development headers were provided in a local test
prefix. The full carbuncle rerun and PGen matrix passed.

The FLD suite's first coupling
sweep initially reported a false failure: all physical steps converged, but
the analysis counted failed *trial* records from the guarded Newton retry as
extra time steps. `coupling_sweep.py` now checks the final accepted status per
cycle/stage. Direct reanalysis of all four saved sweep cases gives four PASS
results; the resumed suite passed the sweep with this corrected analyzer.
A second harness fault arose when its process-tree memory
sampler read `/proc` for a child that had just exited: an uncaught
`ProcessLookupError` abandoned monitoring while the MPI child kept running.
The sampler now tolerates that race and terminates child processes on any
unexpected monitor exception. A 100-process rapid-exit stress check and an
injected exception/child-cleanup check passed. The three affected long-running
children completed and their reports were recovered, with active MPI ranks
held within the local 12-rank budget. Static equilibrium separately tried to reuse an
advection build before the binary existed; the suite now builds that case
independently. These were validation-harness faults, not solver failures.
The mixed-frame matrix also completed all 11 calculations, but its first
postprocessing pass counted an initial rejected Newton trial as a separate
physical step. The same cycle then passed the default backward retry with
`final_max=2.59e-11` against `1e-8` and raw total-energy residual
`5.17e-17`. The parser now selects the final cycle/stage status and records
the retry separately. Reanalysis passed the full fast matrix, with one
accepted backward retry and zero relaxed accepts in that 1729-step pulse.
The same accepted retry initially caused the advection-pulse verifier's
hard-coded `status=converged` timestep counter to reject a completed run.
That counter now includes accepted backward retries. Reanalysis of its saved
static and moving outputs passes all scientific acceptance checks.
This suite started before the final HDF5 EOS loader change. Its isolated
build sources differ from the final source only in that loader and generated
`defs.hpp`; the pulse and shock use the unchanged ideal-gas FLD operator.

The fast radiative-shock preset uses only 64 cells along Mach 5's 6000 cm
domain. Its 93.75 cm cells do not sample the narrow gas-temperature spike;
the failed spike-specific gate is a known resolution effect, while bulk
profile errors are 0.29–1.37% and the run is numerically stable. This
low-resolution smoke test is not a substitute for the archived N2048/4096
uniform/AMR shock validation or a paper figure.

The public source snapshot contains no RSG EOS/opacity payload directories and
no private credentials found by a targeted tracked-text scan. The Tomida and
Semenov tables for the collapse application and the solar EOS/opacity tables
remain external assets. Their original ownership and redistribution terms
must be confirmed before putting those payloads in a public archive; the
software code can be distributed without them. See
[the asset review](../fld_external_asset_review_20261204.md).

The author still needs to select a release name/tag and DOI, review contributor
credit and external data terms, and confirm that the manuscript cites each
figure's actual execution source rather than the later distribution SHA.
Within the tested Cartesian, cubic-cell, double-precision NR-FLD scope, no
unresolved implementation defect remains as a fork-code release blocker.
The cited N64 Mach-5 spike miss is a deliberate under-resolution of a narrow
feature; the complete high-resolution shock evidence is separate. Formal
publication, citation metadata and any Princeton upstream submission remain
author/coauthor decisions.
The selected historical application figures are scientific evidence with
their own source receipts; they are not claimed to have been recomputed on
this candidate. This record qualifies code behavior and does not silently
replace those figure provenances.

## Local reproduction paths

The local raw work is outside the Git tree under `/home/kosuke/simulation/`:

- `athena_fld_release_regression_20261206/` contains standard regression
  harness builds; its `src/` tree matches the candidate.
- `fld_release_closed_box_final_src6c_20261206/final/` and
  `fld_release_thermal_final_src6c_20261206/final/` contain effective inputs,
  source/binary hashes, logs, outputs, JSON summaries and plots. Essential
  portions are in this Git report's `artifacts/` tree.
- `fld_release_thermal_matched_src6c_20261206/matched/` contains the
  cell-average initialized Uniform/AMR paper pair; its 7-point reference
  analysis and selected full 3D fields are archived in this report.
- `fld_release_full_validation_20261206/final_source/` contains the running
  FLD suite.
- `fld_release_table_exact_20261206/` contains the predecessor-source
  table-EOS input, source commit/tree, binary SHA, log and outputs; its compact
  comparison receipt is archived in this Git directory.
- `fld_release_table_final_src6c_20261206/` contains the final-source 12-rank
  30-cycle table-EOS/opacity adaptive-AMR replay.
- `fld_release_omp_run_20261206/` contains the full MPI+OpenMP diffusion
  outputs; the essential input, logs, histories and HDF slices are archived
  in this Git directory.

The underlying input files, analysis code and earlier figure assets are
linked above. No `fld-paper` TeX or figures were edited.
