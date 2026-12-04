# FLD distribution-code freeze for author review (2026-12-04)

## Fixed code identity

- Source commit: `2719d60f079ef089e6800902f7d9a6a9b8112765`.
- `src/` tree: `8d9c05b3d54dde8ac16527498eef76e2e74c67fc`.
- First parent: WOR-202 backup integration `2b199ca1a39b9b6d759a9036e04128ec98ffcb27`.
- Second parent: shared Schur solver integration `c2243804e3c392f3115c85a54da1b0f7e28c05d3`.
- Review worktree: `codex/wor117-publication-integration-20261204`.
- This is a **code freeze**, not a claim that old manuscript figures were computed with this source. Documentation-only commits on the review branch do not change the fixed code identity. No publication tag, release, Zenodo deposit or upstream write is implied.

Do not select another experiment-branch HEAD, silently rebase this identity, or add WOR-203 interpolation to the paper source. Any future `src/` change creates a new candidate and requires a new tree hash and the relevant validation gates. RSG calculations and assets are outside this paper. The research history still tracks RSG table payloads; prepare a clean publication branch or source archive without them before a public fork release. The solar application uses an opacity file whose hash matches one tracked RSG snapshot, so its acquisition/provenance remains a separate figure-recalculation item. See `fld_external_asset_review_20261204.md`.

## Included behavior

The source retains the Newton backward retry and `SchurLinearSolverDriver` connection. Backup is ON by default, retries the same implicit step once with the backward score after the guarded stagnation/gas-dominated conditions, and accepts only under the strict Newton, ordinary total-energy residual and positive-finite-energy checks. `failure_policy=abort` remains the default. The standard tested 3D linear configuration is native FGMRES+MG with no external solver library. Lis and PETSc are optional. The stellar SMR path is experimental.

## Freeze evidence and limits

The no-Lis/PETSc MPI build, 9/9 two-rank dimension cases, and 9/9 native-default equality cases passed. The collapse configuration built. XD saved-restart job 355763 (64 ranks, 30 cycles) strictly converged, preserved finite states and matched the historical short-window collapse fields and histories to the recorded tolerances. Solar job 355764 (56 ranks, 30 cycles) strictly converged with finite fields, matching solver-work counts and major mass/energy histories; no backup fired. The older-binary trajectory did not satisfy a provisional `1e-8` final-field exact-match screen. Paired one-cycle job 355768 agreed to roundoff. The author chose numerical health and physical validity rather than older-binary trajectory agreement as the freeze criterion. A new long-time solar result still needs its own physical/statistical validation, and the paper's selected figures will be recomputed separately.

The historical backup-capable collapse source showed about 3–6% more FLD time without retry triggers. Its low-level cause is unresolved and no speed-neutral claim is made for this freeze. Full long-collapse continuation on this exact source has not been run. The current short restart and solver gates support code freezing, while application-quality figures and performance claims remain separate gates. Exact hashes, job IDs, inputs, restarts and runtime settings are in `fld_reproducibility_manifest_20261204.md` and `wor117_xd_replay_20261204/`.

FLD-disabled two-rank Sod HD and MG-gravity histories matched the pinned Princeton snapshot byte-for-byte. Orszag–Tang MHD/CT completed with finite fields and close conserved histories, but final single-precision fields differ by up to `9.55e-6` relative to the upstream field maximum. In an additional adaptive MHD/CT linear-wave run, both the candidate and upstream produced byte-identical final VTK fields after a cycle-5 restart versus their own 10-cycle continuous run (248 blocks each). This is a separate upstream-porting review item, not evidence of bitwise non-regression across all MHD problems. The MHD AMR/restart gate and outstanding test matrix are recorded in `wor117_nonfld_regression_20261204.md`.

## What must change for a public release

1. Prepare a code publication branch or archive that excludes RSG payloads and research-only examples while preserving the frozen `src/` tree. Record its new full commit or archive hash; the private research commit remains the source-lineage reference.
2. Run the chosen publication applications and figures on a clearly identified source/binary, with new input, table, restart and analysis hashes. Historical figures continue to cite their historical execution identity until replaced.
3. Review authorship, licenses and contributor credits; then create an approved immutable fork release/tag and DOI archive. Do not label this local freeze as that formal release.

For an upstream Athena++ proposal, port the reviewed functionality in the PR sequence in `fld_publication_integration_20261204.md` and rerun non-FLD regressions on the actual upstream-targeted patch series. The upstream repository and Wiki have not been modified.
