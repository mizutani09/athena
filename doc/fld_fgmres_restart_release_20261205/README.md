# FGMRES restart sweep and code-publication gate (2026-12-05)

The restart sweep is a report-only independent branch based on the conservative-AMR default candidate `8c5a659462667a8881d406b5f67459624e60f882` (`src/` tree `4cf09699fae97b59dc11dfa9455789a5e0ea4103`). The tested MPI/HDF5 table-EOS binary SHA-256 is `61f4ade67c927357e5278cee37e075df5ee220528fb61406787a0fa20d976891`. The Tomida material EOS and Semenov opacity SHA-256 values are `742a3456923d4c7056c3705accbcc793af3e0c79408a2f597a0cd9271b13ba43` and `6c42445452bca6aeca1253f31ab049b2ff107dea3601f946b4c61c93db022f94`. The configuration is the same periodic, self-gravitating, adaptive 32³-root protostellar-core case used in the [AMR qualification](../nrfld_amr_default_qualification_20261205/README.md), with 4 MPI ranks for the first-step sweep and 12 ranks for 30-cycle controls. The later author-requested PR #9/#10 integration changed only the fork's paper distribution branch; its source-specific A/B is recorded below. No paper file or Princeton upstream branch was changed.

## Answer to the restart-width question

Increasing the FGMRES restart width **can** remove a Krylov-subspace bottleneck, but it did **not** obtain the requested strict true residual in this table-EOS case. The one-step sweep changes only `nrfld/fgmres_restart` while holding the source, initial state, physics, preconditioner (two MG V-cycles), target `2e-8`, and 300-iteration limit fixed. All strict runs stop on the second linear solve. The first solve reaches the target; the second does not.

| Restart | Iteration limit | Second-solve true relative residual | Basis memory per rank | Strict result |
| ---: | ---: | ---: | ---: | --- |
| 40 | 300 | 4.27470e-8 | 9.95 MB | stopped |
| 80 | 300 | 5.39012e-8 | 19.78 MB | stopped |
| 120 | 300 | 4.39600e-8 | 29.61 MB | stopped |
| 160 | 300 | 4.39600e-8 | 39.44 MB | stopped |
| 240 | 300 | 4.39600e-8 | 59.11 MB | stopped |
| 300 (no restart within 300 iterations) | 300 | 4.39600e-8 | 73.85 MB | stopped |
| 40 | 600 | 4.69873e-8 | 9.95 MB | stopped |
| 120 or 300 | 600 | 4.09654e-8 | 29.61 or 73.85 MB | stopped |

The final residual is recomputed as `||b-Ax||/||b||` after each restart, rather than inferred only from the Arnoldi residual estimate. The width-300 case demonstrates that removing restarts within the 300-iteration budget is insufficient. The 600-iteration controls limit the explanation “only too few iterations.” The same first-step failure at width 80 was observed in the earlier qualification. [Figure: residual and memory](restart_sweep.pdf) ([PNG](restart_sweep.png)); exact inputs, logs, hashes and machine-readable [results](results.json) are under [artifacts](artifacts/).

This is a counterexample to a universal restart-width remedy, not a claim that wider restart is unhelpful in general. In the earlier WOR-203 collapse linear system, width 40 stopped at `3.77e-8` for a `2e-8` target, while width 80 reached `1.90/1.95e-8` in 94/136 iterations at about twice the basis memory. See the [solver audit](https://github.com/mizutani09/athena/blob/515a81f73934c7c3c1c57fa7cc40b105081bd334/doc/fld_error_analysis_20261204/README.md#wor-204--solver-applicability-audit). A wider subspace is therefore useful when the measured problem is actually subspace-limited; the present case has a different residual floor.

## What the existing roundoff audit shows

The source already implements an opt-in `nrfld/fgmres_roundoff_cap` acceptance rule. It compares the correction requested by the Krylov basis with the correction actually stored in double precision. It accepts only when the *recomputed* true residual is below the explicit cap, the predicted residual using the requested update meets the original target, the lost-update contribution explains at least half of the true residual, and the closure mismatch is at most one quarter of it. This does **not** mean that the true residual met `2e-8`.

With `fgmres_roundoff_cap=1e-7` and `fgmres_backward_error_diagnostics=true`, with no WOR-92 inexact environment variables, the first-step control converged for widths 40, 80 and 120. For the failed second solve:

| Width | Iterations | Recomputed true residual | Predicted residual | Lost-update term | Closure mismatch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 202 | 5.16053e-8 | 1.95735e-8 | 4.72301e-8 | 6.24103e-9 |
| 80 | 133 | 4.99153e-8 | 1.98117e-8 | 4.53932e-8 | 5.76038e-9 |
| 120 | 151 | 5.91144e-8 | 1.91644e-8 | 5.56513e-8 | 5.78616e-9 |

The measured update gap supports finite-precision loss as the immediate reason this strict solve stalls. It does not establish that every table-EOS or AMR convergence problem has this cause. The acceptance is bounded, logged as `roundoff_accepted=1`, and can be enabled per input without new solver code. `failure_policy=abort` should remain enabled. The source validation restricts `fgmres_roundoff_cap` to at most ten times `fgmres_threshold`.

### 30-cycle continuation

Both width-40 and width-80 runs with the input roundoff cap completed 30 Newton cycles on 12 ranks, including adaptive refinement from 64 to 120 MeshBlocks (56 created, none destroyed). Each made 61 linear solves; all 30 Newton steps converged. The opacity diagnostic recorded zero out-of-domain, clamped, negative, zero and nonfinite table results. Final density, pressure and radiation energy are positive and finite in the archived HDF fields.

| Width | Strict solves | Audited roundoff acceptances | Total FGMRES iterations | Largest accepted true residual | Largest predicted residual | Basis memory per rank | Measured CPU time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 36 | 25 | 3394 | 9.17909e-8 | 1.95848e-8 | 3.31 MB | 57.9 s |
| 80 | 35 | 26 | 3253 | 9.64335e-8 | 1.91657e-8 | 6.59 MB | 55.2 s |

The width-80 run used 4.2% fewer linear iterations and nearly twice the basis memory. The measured CPU-time difference is one paired run, not a performance guarantee. Both starts have identical saved primitive, magnetic, topology and coordinate arrays. Their late trajectories are close but not identical; changing Krylov acceptance and restart affects nonlinear evolution. The 30-cycle run is a focused code-path test, not a substitute for the selected long collapse trajectory.

## Minimum code and release work

| Priority | Concrete action | Reason and acceptance evidence |
| --- | --- | --- |
| Required before a final source tag | [Athena PR #9](https://github.com/mizutani09/athena/pull/9) (thermal ghost opacity callback) and [#10](https://github.com/mizutani09/athena/pull/10) (bounded tangential positivity) were merged into the fork's paper distribution branch on 2026-12-06 local time. The separate [generic default-on branch](https://github.com/mizutani09/athena/tree/codex/nrfld-amr-default-qualification-20261205) remains to be integrated if that broader default is adopted. | The merged publication source is `428d1d7b882d1f7f27894fba62f5bcaa4cedc06a`, with `src/` tree `c9a01ce08e0901a33e07ccc79b1064e47e0563fb`, identical to tested PR #10. Preserve the Cartesian cubic and unsupported-option guards. No upstream Princeton branch was changed. |
| Required on the integrated source | Run a compact source-matched gate: corrected thermal-wave uniform/AMR pair and coarse/fine energy balance; periodic closed box; Test C fixed/variable limiter; one strong shock; table-EOS adaptive restart with the selected solver input; user-boundary convection smoke test; non-FLD build/regression. Record source/binary/effective-input hashes. | The current reports qualify the stacked candidate, but a merged release source has a new identity. Short gates are enough to catch integration regressions; the long application trajectories need not be repeated solely for source assembly. |
| Required for the table-EOS example if it is presented as supported | Select and publish an explicit linear acceptance policy. The existing `fgmres_roundoff_cap=1e-7` with target `2e-8`, restart 40 or 80, max 300 and two MG V-cycles passed this 30-cycle test. Verify the exact selected application checkpoint after integration. State the cap and the observed `roundoff_accepted` count in reproducibility material. | A restart increase alone failed. The input-parameter route avoids relying on experimental `ATHENA_WOR92_INEXACT_*` environment flags; no FGMRES algorithm edit is required for this measured case. Strict `2e-8` convergence must not be claimed when an audited cap is used. |
| Required for code publication | Update `SOURCE_VERSION.md`, the user guide, reproducibility manifest, supported-mesh table, solver-input examples and known limits to the final commit. Pin an immutable tag and a build/test receipt; supply exact figure inputs, execution source/binary hashes, external-table checksums and acquisition/license terms. | Current `SOURCE_VERSION.md` and user guide still name `07a56f059` / `746a47b...`. The manuscript [Draft PR #16](https://github.com/mizutani09/fld-paper/pull/16) states that #9/#10 are unmerged; manuscript claims must be reconciled with the final source. Public release or upstream submission remains an author decision. |
| Documented limit; no new solver required for this paper | Keep the existing fail-fast behavior for unsupported noncubic/curvilinear AMR; describe the lagged thin-front accuracy limit and the very-cold radiation-floor mismatch. Avoid claiming support for untested combinations or strict conservation for applications with open boundaries. | These are separately measured implementation/closure limits. Supporting new geometries, a nonlinear limiter update or microkelvin thermal-wave states would require additional development and regression, outside the selected paper cases. |

The manuscript should distinguish strict true-residual solves from capped roundoff acceptance, and should avoid a blanket sentence that increasing FGMRES restart resolves convergence difficulties. A concise supported statement is: “A wider restart resolved a subspace-limited collapse solve, whereas a table-EOS adaptive case was limited by finite-precision update loss and used an explicitly bounded roundoff acceptance.” This is a technical handoff; the manuscript Codex owns TeX changes. Upstream patch decomposition, no-FLD cross-platform testing, final licensing and DOI/tag decisions remain in WOR-114/117/90.

## Check on the exact PR #9/#10 merge source

Both PRs were merged sequentially into the fork's `codex/wor117-fld-paper-distribution-20261204` branch: #9 at `2199ed2e40f2203947ed902d0a8a9566e2bbd6a7`, then #10 at `428d1d7b882d1f7f27894fba62f5bcaa4cedc06a`. PR #10 was retargeted from the #9 feature branch to the distribution branch before merging. The resulting `src/` tree exactly equals the reviewed #10 head tree; the Princeton upstream repository was untouched.

I rebuilt that exact merged source (binary SHA-256 `4e058a60b058fc759038fee939ec0b0c960ad72204db1220425aabadec1258e5`) and replayed the first table-EOS AMR step with the conservative mode explicitly selected, because the *generic* default-on branch is separate. The strict `2e-8`, width-40, 300-iteration run stopped at **4.2746961004e-8**, exactly the same residual as the pre-merge default-on branch. With only the input `fgmres_roundoff_cap=1e-7` plus diagnostics added, it converged; the second solve accepted at 202 iterations and true residual **5.1605268633e-8**. [Effective inputs, environment flags, compressed logs and checksums](postmerge/result.json) document the A/B. This excludes PR #9/#10 merging as the cause of the table-EOS strict-stop observation.

The “previously successful” paper collapse check used a **different state**: a 64-rank, 30-cycle continuation from an already evolved **cycle-2400 restart**. Its 90 FGMRES solves had worst strict true residual `1.72304e-8`, below the same `2e-8` target ([source and run receipt](../fld_reproducibility_manifest_20261204.md)). By contrast, the fresh 32³-root table-EOS core had already stopped on its initial step in the [2026-11-07 WOR-92 roundoff audit](../../tst/nrfld_validation/wor92_roundoff_mechanism_results_20261107/summary.json): 300 iterations, true residual `3.87966e-8`, target `2e-8`. Thus the historical record contains both a successful evolved-state replay and a failed fresh-initial-state strict solve. The solver's difficulty depends on the state, opacity/EOS coefficients, mesh and requested tolerance; it is not a newly introduced failure of the merged PRs.

## Reproduction and integrity

The exact `input.used`, compressed full log and binary checksum for every control are under [artifacts](artifacts/); build identity is in the [receipt](build_receipt.txt). The final primitive HDF for both 30-cycle runs is included. Run [scripts/reproduce.sh](scripts/reproduce.sh) with a case name and fresh output directory; the table file paths in the inputs refer to the local qualification bundle and must be replaced on another machine. [scripts/analyze.py](scripts/analyze.py) regenerates [results.json](results.json), the plot and [manifest.json](manifest.json); [scripts/validate.py](scripts/validate.py) verifies the archived-file hashes. The 30-cycle comparison uses HDF output for positivity only; the six-digit history mass column is not a roundoff-level conservation diagnostic.
