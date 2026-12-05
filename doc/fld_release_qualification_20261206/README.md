# NR-FLD fork release qualification (2026-12-06)

## Candidate identity and scope

The release-preparation integration is on
`codex/wor117-fld-paper-distribution-20261204`. Its qualified numerical
source tree is `8d9263016c7ecd864e4f7e382c1e2e5dd1dc4c29`. It includes
PR #9's thermal-wave ghost-opacity fix, PR #10's bounded tangential AMR
reconstruction, and the conservative common-face AMR operator as the default
on supported Cartesian cubic meshes. The publication fork and Princeton
upstream are distinct; this work did not change upstream.

Relative to the first default-on source tree `4cf09699fae97b59dc11dfa9455789a5e0ea4103`,
the only `src/` edits replace the default end of an optional FLD diagnostic
time window with `std::numeric_limits<Real>::max()`. For the double-precision
paper calculations, this does not change the numerical operator or stopping
rules. The configuration script now rejects `-float -nrmgfld`: a complete
single-precision FLD build exposed type mismatches across FLD, Multigrid and
the FLD Riemann solver, and no single-precision solver accuracy qualification
exists. Ordinary non-FLD `-float` and double-precision FLD configurations
both pass the configuration check.

The existing optional FGMRES roundoff cap and precision-floor controls remain
default OFF for historical reproduction. No new cap, precision fallback, or
solver acceptance path was added. The recommended table-EOS example uses
ordinary `fgmres_threshold=1e-7`, restart 40, maximum 300 iterations and two
MG V-cycles. `failure_policy=abort` remains the solver default.

## Completed numerical checks

| Gate | Result | Evidence |
| --- | --- | --- |
| Standard `nrmgfld` regression after the two-line diagnostic fix | **9/9 PASS**, including MPI/HDF5 opacity and single-precision closure-header checks | Local `fld_release_regression_20261206_nrmgfld_final.stdout` and `.log` |
| Corrected closed-box conservation on the final `src/` tree | Five tolerance/CFL controls PASS; maximum relative mass drift `8.66e-15`, total-energy drift `8.77e-15` | `fld_release_closed_box_20261206/final_source/summary.json` |
| 3D thermal wave, final `src/` tree | Four uniform/AMR fast cases PASS; 101/101 strict Newton steps in each high-resolution pair. At `dx=6.25 cm`, Uniform and AMR each give `Tgas` contrast L1 `0.00868229809`; mass drift zero, total-energy drifts `7.19e-15` and `6.20e-16` | `fld_release_thermal_20261206/final_source/summary.json` |
| Fresh table-EOS/opacity adaptive AMR on pre-diagnostic source | 100/100 physical Newton updates, 256 ordinary FGMRES solves with true relative residual at most `9.94470e-8`; no cap or inexact acceptance | [Plain-threshold report](../fld_table_eos_plain_threshold_20261206/README.md) |
| Exact-current-source table-EOS/opacity adaptive AMR | **30/30 Newton steps**, 71 FGMRES solves, all ordinary true residuals at most `9.94470e-8`; no nonstandard acceptance. The full-precision history is byte-identical to the pre-diagnostic source control, and every saved HDF numeric array is equal | [Replay results](table_replay_results.json), [input/log/field/hash receipt](artifacts/table_exact_30cycle/), [comparison script](analyze_table_replay.py) |
| GNU MPI+OpenMP double-precision diffusion | Two MPI ranks, 40 cycles, 1 versus 2 OpenMP threads: both complete, full histories byte-identical and all initial/final HDF numeric arrays equal | [Thread comparison](omp_diffusion_results.json), [input/log/output receipt](artifacts/omp_diffusion/), [script](analyze_omp_diffusion.py) |
| Archived paper-ready coupling, Marshak, shock-tube and closed-box figure data | 68/68 archived-file SHA-256 checks match the original PR #8 package | [Verification package](../fld_paper_verification_20261205/README.md) |

The thermal-wave AMR high-resolution case has 56 coarse and 64 refined
MeshBlocks, versus 512 uniform MeshBlocks at the same finest spacing. The
AMR–uniform comparison in the saved single-precision HDF fields is zero to
file precision, including coarse cells adjacent to refinement. This does not
assert bitwise equality of internal double-precision states. The measured
10 K front at the final time is `59.71844 cm` in both grids; the similarity
reference is `55.48039 cm`. The front threshold already differs at the
initial time because the sampled initial profile and threshold convention
are distinct from the continuous similarity front; this is not evidence of
an AMR-specific propagation error.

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
The MPI+OpenMP diffusion binary SHA-256 was
`e719f9caa30652930a75c9d58f0173e19525b88b52f0b3ad7a68b6b2860e68af`.
Its two thread-count runs used the same exact input and binary; their runtime
logs differ in timing, while scientific history and HDF arrays agree.

## Remaining release gates

The broad standard HD/MHD/gravity/EOS/AMR/MPI/output/PGen regression and the
12-case FLD fast validation suite are running. The latter's first coupling
sweep initially reported a false failure: all physical steps converged, but
the analysis counted failed *trial* records from the guarded Newton retry as
extra time steps. `coupling_sweep.py` now checks the final accepted status per
cycle/stage. Direct reanalysis of all four saved sweep cases gives four PASS
results; the suite will be resumed with this corrected analyzer after its
other cases finish. No solver change was required.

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
The selected historical application figures are scientific evidence with
their own source receipts; they are not claimed to have been recomputed on
this candidate. This record qualifies code behavior and does not silently
replace those figure provenances.

## Local reproduction paths

The local raw work is outside the Git tree under `/home/kosuke/simulation/`:

- `athena_fld_release_regression_20261206/` contains the standard regression
  harness build; its `src/` tree matches the candidate.
- `fld_release_closed_box_20261206/final_source/` and
  `fld_release_thermal_20261206/final_source/` contain effective inputs,
  source/binary hashes, logs, outputs, JSON summaries and plots.
- `fld_release_full_validation_20261206/final_source/` contains the running
  FLD suite.
- `fld_release_table_exact_20261206/` contains the exact-source table-EOS
  input, source commit/tree, binary SHA, log and outputs; the compact receipt
  needed to rerun the comparison is also archived in this Git directory.
- `fld_release_omp_run_20261206/` contains the full MPI+OpenMP diffusion
  outputs; the essential input, logs, histories and HDF slices are archived
  in this Git directory.

The underlying input files, analysis code and earlier figure assets are
linked above. No `fld-paper` TeX or figures were edited.
