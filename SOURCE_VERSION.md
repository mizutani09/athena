# FLD publication source version

## Current measured paper-distribution source (2026-12-06)

The current fork publication branch
`codex/wor117-fld-paper-distribution-20261204` contains the measured
solver commit `54494e9ee31c8abf87e2a7b9429748516383dd5d` from PR #12.
Its exact `src/` tree is `62db17d416cd7f2e733b134d95f939a7c33746cf`.
Relative to the preceding `c1601bde` source, only three solver files
changed to hoist interface-mode flag checks out of repeated inner loops;
solver algorithms, tolerances and defaults are unchanged. PR #13 added
the final-code performance inputs, binary/source hashes, 60 validated
production run records, Figure 11 and Table 1, and English paper wording.
It was merged as `2b34bd22424e1072c40e3ee734f3f3378bfb6172`, whose
`src/` tree remains `62db17d416cd7f2e733b134d95f939a7c33746cf`.
See the [performance campaign](tst/nrfld_validation/postmerge_performance_20261206/README.md)
for the exact benchmark conditions. The manuscript TeX and Princeton
upstream are separate and were not changed. No official publication tag
or release is asserted by these commits.

## Earlier integrated paper-distribution candidate (2026-12-06)

At this earlier stage, the fork branch `codex/wor117-fld-paper-distribution-20261204`
contains PR #9 (thermal-wave ghost opacity), PR #10 (bounded AMR tangential
reconstruction), and the qualified conservative-AMR default. Release-preparation
integration `f1c87418610f01895b12a520e75be204ae638193` has `src/` tree
`6c12005803535e0e57a4dd1e751db847fed7482f`. Relative to the first
default-on integration `b0d2e650e`, subsequent source fixes make the optional
FLD diagnostic time window representable, retain ordinary non-FLD
single-precision builds, guard an MHD LHLLD face-velocity write, and support
the legacy three-field HDF5 EOS schema. The double-precision FLD numerical
operator and stopping rules are unchanged. `configure.py` explicitly requires
double precision for NR-FLD. See [the release qualification report](doc/fld_release_qualification_20261206/README.md)
and [the conservative-AMR report](doc/nrfld_amr_default_qualification_20261205/README.md).
This is a fork branch, not a Princeton upstream merge or a formal release.
Historical figure execution sources remain those in their individual receipts.

## RSG-free FLD paper code freeze (2026-12-04)

The earlier paper code reference was `07a56f059cef8e60bbd9589ed574e3636e6fc353`
on `codex/wor117-fld-paper-distribution-20261204`, with `src/` tree
`746a47b858197419a21ad9662da3c6f3a92b5487`. This is the integrated
NR-FLD, WOR-202 guarded backward retry, and native Schur-solver source
**without RSG-specific problem generators**. Its public-history candidate
was built from the upstream common ancestor with the reviewed RSG-free
source snapshot. RSG payloads and research validation archives are absent
from the distribution commit. The preserved research branch is
`codex/wor117-rsg-research-preserved-20261204` at
`ed103408b1a3c65e56093cdd99df261ad761d5e1`.

Relative to original merge `2719d60f0`, this code removes four RSG pgens,
one RSG-only Makefile dependency, and RSG-specific wording in shared solver
diagnostics/comments. Shared solver logic is unchanged. Source tests and
remaining pre-tag requirements are recorded in
[doc/fld_code_freeze_20261204.md](doc/fld_code_freeze_20261204.md).
The historical paper figures did not use either integrated source. No formal
tag, release, upstream merge or upstream Wiki change is asserted.

## Historical combined publication and Schur solver research candidate

The earlier source reference for publication preparation was merge commit
`2719d60f079ef089e6800902f7d9a6a9b8112765` on
`codex/wor114-backward-backup-integration-20261204`; its `src/` tree is
`8d9c05b3d54dde8ac16527498eef76e2e74c67fc`. Its first parent is
`2b199ca1a39b9b6d759a9036e04128ec98ffcb27` (the guarded WOR-202
backup candidate), and its second parent is
`c2243804e3c392f3115c85a54da1b0f7e28c05d3` (Schur solver development).
The independent WOR-117 research preparation branch starts at this exact merge commit.
Its documentation commits do not retroactively change the source used for
historical simulations. The earlier `53bf2ee178cc50754decdc6cc4b51e928141f2c1`
is a comparison source, not the current publication candidate. The merged
research branch is retained for RSG and source-lineage inspection.

This merge retains the Newton backward retry and connects NR-FLD to
`SchurLinearSolverDriver`. Its source default is native FGMRES with MG for
the tested 3D configuration; Lis and PETSc are opt-in. The historical
publication figures were computed before the WOR-202 backup and this solver
merge. Cite their recorded execution source, input, table and binary hashes
separately from the current RSG-free distribution candidate. The exact effective
settings and validation gaps are tracked in
[doc/fld_publication_integration_20261204.md](doc/fld_publication_integration_20261204.md)
and [doc/fld_reproducibility_manifest_20261204.md](doc/fld_reproducibility_manifest_20261204.md).
No official release or upstream integration is asserted. WOR-203
interpolation changes are not adopted into the publication candidate.

## Historical guarded NR-FLD backup integration stage (2026-12-04)

The earlier independently reviewable backup stage was branch
`codex/wor114-backward-backup-integration-20261204`, source commit
`9c3d04b84e72f0f6444a49edfdfff35d28550b69`, with `src/` tree
`de3cc4ef39964a567a072b9cee185978a9734cfb`. It adds the guarded
WOR-202 backward-error retry to the earlier `53bf2ee` candidate. The
original WOR-114 worktree remains at that commit. The default retry is ON
after two accepted Newton residual ratios of at least 0.95 or the specified
gas-dominated failure; acceptance still requires strict backward-score
convergence, the ordinary total-energy residual gate, and positive finite
energies. The default failure policy is `abort`.

The matched short-window Verification, AMR restart, collapse and Convection
evidence is in
[doc/wor202_adaptive_backward_retry_20261204.md](doc/wor202_adaptive_backward_retry_20261204.md).
XD `M-debug` profiling in
[doc/wor202_backup_performance_debug_20261204.md](doc/wor202_backup_performance_debug_20261204.md)
localized a 3–6% collapse source-associated timing difference to local
FGMRES Schur matrix-vector work, with unchanged solver work counts and no
backup triggers. Its precise binary/runtime cause remains unresolved; this
cost accompanies the candidate. Historical paper figures predate the new
backup, so their execution provenance must remain distinct. No official
publication tag or merge is asserted here. WOR-203 interpolation changes
are excluded.

## Unified application-code review freeze (2026-12-02)

The current combined collapse-v2 and 48 km solar **application-code candidate**
is branch `codex/wor114-paper-integration-clean-20261130`, with `src/` tree
`1d21dc6fb552db66c146dada1adba0d8e0972561`. Its scope, exact input
and table receipts, XD 48 km same-restart and imported-volume gates, and
historical figure provenance are in
[doc/fld_unified_publication_source_20261202.md](doc/fld_unified_publication_source_20261202.md).
Lis experiments are outside this source. The historical WOR-187 sample
performance binaries retain separate source identities and are not timing
measurements of this combined candidate. No official tag or merge exists.
The prior XD short application gates used `src/` tree
`7d54c743eab85a87f5642d145a41efc95d494a95`. The only later source
change is the upstream-compatible HDF5 declaration/reader guard; HDF5 and
no-HDF5 table-MHD builds passed. See
[doc/fld_upstream_readiness_20261202.md](doc/fld_upstream_readiness_20261202.md)
for the current Princeton upstream conflict audit.

## Historical first-core v1 review record (2026-11-20)

The immutable source and run identity below describe the earlier selected
first-core execution. The later paper collapse-v2 run has a staged source
lineage recorded in the unified document above; neither figure set has been
regenerated from the combined candidate.

Status: **review candidate, not an official release**  
Recorded: 2026-11-20 JST

## Immutable solver identity

- Solver `src/` tree: `c4ab200383c7317a2feccc50aa9578d5cf71478d`
- Full source used by the selected collapse execution:
  `ff60f8f07842acb00e7753932bcfe30867e3a66e`
- Collaborator branch: `collab/protostellar-collapse-first-core-v1`
- Immutable collaborator tag: `protostellar-firstcore-v1`
- Publication review branch: `codex/wor114-collapse-candidate-20261116`
- Review PR: GitHub Draft PR #4

Documentation-only commits on the review branch may change its `HEAD` without
changing the immutable solver tree above.  Cite both a pinned full commit and
the `src/` tree.  Do not cite fork `master` as the FLD paper source.

No official publication tag has been created and no merge to `master` is
authorized by this file.

## Selected application

The primary paper application is the non-rotating, non-magnetized,
three-dimensional Cartesian-AMR protostellar collapse with tabulated H/He EOS
and variable Semenov opacity through a first-core candidate.  Its input,
external-table, binary, output, and figure hashes are in
`tst/nrfld_validation/publication_application_manifest_20261120.json`.

Start with `COLLABORATOR_START_HERE.md` for a portable one-step acceptance
test and the fixed input.  The exact input SHA-256 is
`aad81db83087d27351db59ef70b9b14a68e8a2dc3e6fc164a4cb73e8d413e7e6`.
External tables are not bundled in public Git.

The acceptance test was repeated from review commit `2fe5102c` on
2026-11-20 with two MPI ranks.  It reproduced the recorded binary hash,
converged one Newton solve with two bounded-inexact FGMRES accepts, and had a
gas-mass relative change of `-3.22e-15`.  The compact machine-readable record
is `examples/protostellar_firstcore_v1/review_head_repeat_20261120.json`.

The selected paper figures, caption drafts, and claim boundary are collected
in `tst/nrfld_validation/publication_applications_20261120.html` and
`doc/fld_application_selection_20261120.md`.

## Qualified numerical path

The recorded collapse configuration uses Newton--FGMRES with MG
preconditioning, the conservative supported AMR interface, shared face
coefficients, assembled global Jv, table EOS/opacity, regrid/restart, and a
bounded-inexact linear true-residual cap of `1e-7`.  Outer Newton acceptance is
separate and remains strict.  The exact source has evidence for diffusion,
Jeans AMR, local exchange, periodic conservation, streaming, coupled AMR
restart, and the mixed-frame fast matrix, summarized in
`doc/fld_collapse_source_delta_20261116.md`.

## Known limits and separate branches

- The application does not demonstrate a matched Mayer et al. reproduction,
  second-core formation, high-temperature opacity validity, or resolution
  convergence of its Cartesian angular imprint.
- The ambient reset is a deliberate energy source/sink; full-domain total
  energy is not conserved by design.
- Semenov Planck extinction is used as an absorption proxy.
- The solar local-convection result is a secondary limited application.  Its
  historical evidence and the clean default-off WOR-174 option are tracked
  separately.  The clean option passed its mature same-restart A/B in XD job
  343705, but neither it nor the historical solar diff is silently part of
  this collapse source.
- WOR-123 inexact-stagnation, WOR-124 table-MHD/strong-field work, and
  WOR-120/122 RSG high-order/SMR work are separate opt-in research lines and
  are not automatically integrated.
- A new problem generator, boundary condition, geometry, EOS/opacity table,
  non-cubic mesh, rotation, or magnetic field requires a new scoped gate.
- Do not enable `ATHENA_NRFLD_LEGACY_INTERFACE=1` for a supported conservative
  AMR claim.

## Finalization checklist

Before an official paper release, the author must review Draft PR #4, decide
whether the now-qualified clean WOR-174 solar option belongs in the release
source, select the full commit to tag, and approve the tag and any merge.  The
WOR-174 result recommends the option only for the tested solar application,
not as a global FLD default.  Future upstream patch preparation is WOR-117 and
is not a paper release prerequisite.
