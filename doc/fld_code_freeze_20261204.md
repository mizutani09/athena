# FLD distribution-code freeze for author review (2026-12-04)

## Fixed code identity

- Paper code commit: `07a56f059cef8e60bbd9589ed574e3636e6fc353`.
- Paper `src/` tree: `746a47b858197419a21ad9662da3c6f3a92b5487`.
- Distribution branch/worktree: `codex/wor117-fld-paper-distribution-20261204` / `athena-wor117-fld-paper-distribution-20261204`.
- Preserved RSG research branch: `codex/wor117-rsg-research-preserved-20261204` at `ed103408b1a3c65e56093cdd99df261ad761d5e1`.
- Original integrated source lineage: merge `2719d60f079ef089e6800902f7d9a6a9b8112765`; first parent WOR-202 backup `2b199ca1a39b9b6d759a9036e04128ec98ffcb27`; second parent Schur solver `c2243804e3c392f3115c85a54da1b0f7e28c05d3`.
- This is a **code freeze**, not a claim that old manuscript figures were computed with this source. Documentation-only commits on the review branch do not change the fixed code identity. No publication tag, release, Zenodo deposit or upstream write is implied.

Do not select another experiment-branch HEAD, silently rebase this identity, or add WOR-203 interpolation to the paper source. Any future `src/` change creates a new candidate and requires a new tree hash and the relevant validation gates. RSG calculations and assets are outside this paper. The distribution snapshot omits RSG table payloads, dedicated sources and 39 research evidence tarballs. Its `src/` tree matches the locally tested RSG-free source commit `f6924d0dca4a8a3c365fdda2b5c44b10bf753c32`; the distribution commit has a clean parent at the upstream common ancestor. The solar application uses an opacity file whose hash matches a snapshot retained on the RSG branch, so its acquisition/provenance remains a separate figure-recalculation item. See `fld_external_asset_review_20261204.md`.

## Included behavior

The source retains the Newton backward retry and `SchurLinearSolverDriver` connection. Backup is ON by default, retries the same implicit step once with the backward score after the guarded stagnation/gas-dominated conditions, and accepts only under the strict Newton, ordinary total-energy residual and positive-finite-energy checks. `failure_policy=abort` remains the default. The standard tested 3D linear configuration is native FGMRES+MG with no external solver library. Lis and PETSc are optional. RSG and stellar SMR problem generators are absent from this distribution tree.

## Freeze evidence and limits

On this RSG-free `src/` tree, the no-Lis/PETSc MPI build, 9/9 two-rank dimension cases and 9/9 native-default equality cases passed. The collapse and solar configurations both built. XD saved-restart job 355763 (64 ranks, 30 cycles) belongs to the earlier research merge `2719d60f0`: it strictly converged, preserved finite states and matched the historical short-window collapse fields and histories to the recorded tolerances. Solar job 355764 (56 ranks, 30 cycles) on that same earlier merge strictly converged with finite fields, matching solver-work counts and major mass/energy histories; no backup fired. The older-binary trajectory did not satisfy a provisional `1e-8` final-field exact-match screen. Paired one-cycle job 355768 agreed to roundoff. The author chose numerical health and physical validity rather than older-binary trajectory agreement as the freeze criterion. Exact-source XD replays 355816 and 355817 subsequently completed; their results are summarized below. A new long-time solar result still needs its own physical/statistical validation, and the paper's selected figures will be recomputed separately.

Local RSG-free binary SHA-256 values: no-Lis/PETSc diffusion MPI build
`d11813bdc60aab73b49f65c0db7b6fff43b20d66424193f5bfa09a9c143bee52`,
collapse configuration
`ac040e58557fc1ae70130c1fe52506e418e84c03c33d0d6028e6dda0471945f6`,
solar configuration
`6183772a5497aced05595c2a362b77842dcbf1612bb73e3c9bfc9ac24f9547f1`.
Dimension/default CSV SHA-256 values are
`76ddfedb89837799a8be9bcbff0de2b3613b0d5e297945468ae9df742f6d8442`
and `8addf529dcb29b2539c2bff90235ac48b5fe9455de135be817b5b60dd18ed124`.

The exact distribution source subsequently completed XD saved-restart jobs 355816 (collapse, 64 ranks, 30 cycles) and 355817 (solar, 56 ranks, 30 cycles), both with exit `0:0`, all Newton calls converged, and no backward retry. Their history/solver comparison and hashes are in `wor117_xd_replay_20261204/`; the final HDF field arrays were not compared in this new replay. The historical backup-capable collapse source showed about 3–6% more FLD time without retry triggers. Its low-level cause is unresolved and no speed-neutral claim is made for this freeze. Full long-collapse continuation on this exact source has not been run. The current short restart and solver gates support code freezing, while application-quality figures and performance claims remain separate gates. Exact hashes, job IDs, inputs, restarts and runtime settings are in `fld_reproducibility_manifest_20261204.md` and `wor117_xd_replay_20261204/`.

The exact distribution source passed two-rank FLD-disabled Sod HD, Orszag–Tang MHD/CT and Jeans MG-gravity smoke runs. The Jeans history matched pinned Princeton byte-for-byte; Sod physical rows matched after deduplicating output rows; MHD final VTK and history matched the previous integrated research source byte-for-byte. MHD final single-precision fields still differ from upstream by up to `9.55e-6` relative to the upstream field maximum. In an earlier adaptive MHD/CT linear-wave run, both the research candidate and upstream produced byte-identical final VTK fields after a cycle-5 restart versus their own 10-cycle continuous run (248 blocks each). This is a separate upstream-porting review item, not evidence of bitwise non-regression across all MHD problems. Exact-source receipts are in `wor117_distribution_local_20261204/`; the AMR/restart and outstanding matrix are in `wor117_nonfld_regression_20261204.md`.

## What must change for a public release

1. The RSG-free distribution snapshot and exact-source short application replay are prepared. Confirm the tree/content audit and decide whether to require a final HDF physical-field comparison before tagging.
2. Run the chosen publication applications and figures on a clearly identified source/binary, with new input, table, restart and analysis hashes. Historical figures continue to cite their historical execution identity until replaced.
3. Review authorship, licenses and contributor credits; then create an approved immutable fork release/tag and DOI archive. Do not label this local freeze as that formal release.

For an upstream Athena++ proposal, port the reviewed functionality in the PR sequence in `fld_publication_integration_20261204.md` and rerun non-FLD regressions on the actual upstream-targeted patch series. The upstream repository and Wiki have not been modified.
