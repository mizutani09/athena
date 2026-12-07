# WOR-114 source unification gate, 2026-11-30

This report preserves the experimental integration chain and its original
commit IDs. The clean review branch
`codex/wor114-paper-integration-clean-20261130` cherry-picks the accepted
source units and has the same post-solar `src/` tree documented in
`doc/fld_unified_source_candidate_20261130.md`; rejected trial commits are
not in its history.

## Source identity and isolated commits

The publication review branch `codex/wor114-collapse-candidate-20261116` at
`a0464082941c2b21029fcdb742487a6696b06a7c` has pinned `src/` tree
`c4ab200383c7317a2feccc50aa9578d5cf71478d`. The separate integration
branch `codex/wor114-source-unify-20261130` first added two source commits:

1. `33a3cb420d38ffd017fedab769bdf1c5b2047a3d`: preserve the magnetic
   contribution to total energy in the general-EOS FLD exchange (WOR-112),
   `src/fld/fld.cpp` only.
2. `bde7b92cc`: pair Planck and Rosseland table lookups on a shared grid,
   and add an opt-in scalar-equivalence probe to `test_opacity_table`.

The resulting pre-gradient `src/` tree is
`fd86c4bcf479bcc572daa2407fb627d49a8ea103`. A new XD checkout of the
review branch plus the exact local diff was staged at
`/work/mizutaniks/wor114/source_unified_candidate`. Its staged `src/` tree
is byte-for-byte the same Git tree hash. The patch has SHA-256
`d1996d5e5784c3da57edfa3cb39d39a3525313248c4b26f7a5860279953539b5`.
Neither the old review branch nor the WOR-187 measured source was modified.

## Local gates

GNU/MPI/HDF5 builds passed for general-EOS MHD/FLD, and the unified branch
also built with the selected table-EOS protostellar-collapse configuration
(`--prob=protostellar_core_fld --eos=general/eos_table -b --grav=mg -nrmgfld
--flux=hlld_fld --nscalars=1 -hdf5 -mpi`). A separate temporary 8³ periodic
general/ideal MHD/FLD one-step smoke used an adapted performance pgen, then
restored that pgen before the first commit. It converged in four Newton
iterations, final reported nonlinear true-residual max `8.8165e-13`, with
finite fields; primitive-field mass and gas+kinetic+magnetic+radiation energy
proxies were identical at the printed precision. That smoke used an
unvalidated legacy interface and is not an AMR/application gate.

`verify_wor114_paired_opacity.py` builds synthetic positive tables and calls
the opt-in probe. Scalar and paired outputs matched exactly for seven cases:
interior, grid node, upper boundary, clamp, extrapolate, and log10-valued
pressure and OPAL-logR axes. This tests interpolation equivalence, not solver
cost or general EOS physics.

The follow-up test-only commit makes `nrfld_performance` accept an explicit
uniform `problem/b0` (default 0.1) and reads its configured gamma directly,
so its periodic test can use the general/ideal EOS. With GNU MPI/HDF5 double,
`--prob=nrfld_performance --eos=general/ideal --flux=hlld_fld -b -nrmgfld
-mpi -hdf5 -h5double`, `verify_wor114_mhd_energy.py --binary bin/athena`
completed two 16³, 8³-block, two-rank, two-step runs. For both B=0 and
B=(0.1,0.1,0.1), full-volume mass and the primitive gas+kinetic+magnetic+
radiation energy sums agreed exactly at double precision between initial
and final snapshots. Their maximum reported nonlinear true residuals were
`9.959e-13` and `1.041e-12`; all primitive fields were finite, and density
and gas pressure were positive. This is a periodic conservation regression
for the general-EOS MHD exchange; it does not replace a table-MHD application
or AMR/restart gate. The test-only pgen change postdates the exact XD source
tree hash reported above; production solver files are unchanged.

## XD2000 exact-snapshot A/B

Jobs **351707** (runs) and **351708** (full-volume comparison) completed with
exit `0:0`. The source was the exact WOR-187 measured table-collapse snapshot
`/work/mizutaniks/wor183/source_collapse_mgfast_min5`, whose original binary
SHA-256 is
`68507e8d296ceaad3a75fee6a8489d11dd3519ff8f79a1bec465c2ddc2bcd20d`.
The scalar control copied that tree and changed only its collapse pgen call
from paired lookup back to two scalar lookups. Its rebuilt binary SHA-256 is
`54112171a3c51a11a934d9480a7510493df5dc5e1925c1b8e58713c4dd519ed2`.
Both used the same B32 table-EOS/opacity AMR restart, 64 ranks on M-test-a,
strict FGMRES threshold `2e-8`, and the same one-step output configuration.

Both runs reached cycle 2401 and converged in three Newton iterations, with
opacity out-of-domain/clamp/negative/zero/nonfinite counts all zero. At the
same physical time, the final full-volume primitive and FLD HDF5 fields over
**4,852 MeshBlocks** are identical: maximum field-relative difference `0.0`
and zero nonfinite cells. Both history files have two rows and 39 columns and
are exactly equal. The full report is
`/work/mizutaniks/wor114/opacity_pair_ab_351707/comparison.json`, SHA-256
`4750e786a9b188a6cd8a4549c896b6693266ab01a1769cffcae93819b1769a44`.
An exact local copy of the report is
`wor114_results_20261130/opacity_pair_xd_351707.json`. This is a numerical
equivalence check; one step does not measure a useful speed ratio.

## Unified-source XD gate

Job 351711 attempted the matched review-base/unified build but failed at
configuration: `--cxx=icpx` selected Intel flags while the MPI wrapper
remained `mpicxx` (GNU). No numerical result came from that job. The script
was corrected to specify `--mpiccmd=mpiicpx`; job 351712 built both binaries,
then stopped before a numerical step because its command line set
`output1/dt`, which the fixed input does not contain. Both failures were in
the test harness. Jobs **351715/351716** reused the built binaries with the
fixed input's output settings and completed with exit `0:0`. Source, input,
table and binary hashes are written under
`/work/mizutaniks/wor114/unified_b0_351715/`. The two binaries have SHA-256
`2fb2141053e7c413ab772d9a0004633876273331cf32e8a37b4022cc088e545b`
(base) and
`b113843202394360d186ce2c1c6a0accdd6cc2646564a4e4b6f4a41122787a86`
(unified). The input is the pinned first-core input SHA-256 `aad81db8...`;
table hashes match those in the WOR-187 source handoff.

Both B=0 runs reached cycle 1 and converged in two Newton iterations without
nonfinite output. Their final full-volume primitive and FLD outputs have the
same time and 120 MeshBlocks. Gas density differs by at most `1.69e-16`
relative to its field scale, pressure by `5.04e-13`, and Er by `2.02e-12`;
the FLD diagnostic output fields match exactly. The aggregate maximum
`5.66e-4` is the relative error of `defect-phi`, whose absolute difference is
only `2.12e-22` and scale `3.74e-19`. The 39-column histories have matching
mass and relative total-energy difference `5.02e-13`, but are **not exactly
equal**. Most nonzero physical columns differ by `<=2.02e-12` relative to
their scales; a near-zero cancellation-sensitive `Lz` column differs by
`2.60e33` cgs or 26% of that column's tiny reference value. This requires
separate interpretation before claiming angular-momentum equivalence.
Reported final nonlinear max residuals are `4.36e-6` and `4.95e-6`, both
accepted by the configured solver. The raw full-volume report is local
`wor114_results_20261130/unified_b0_xd_351715.json`, SHA-256
`78e832551a0ab61953912b775ab211009943efd9e530561bbec4b17dd9650e4f`.
The one-step B=0 gate supports bounded roundoff-level agreement of the main
fields; it is not a long collapse or MHD claim.

Jobs **351719** and **351721** then used the **same base cycle-1 restart** for
both binaries, advanced to cycle 2, and compared final primitive fields and
history. Both runs converged in two Newton iterations; final max nonlinear
residuals were `4.123e-6` and `4.123e-6`. Over 120 blocks, density differed by
at most `1.69e-16`, pressure `3.33e-11`, and Er `1.34e-10` relative to field
scale; time agreed and no nonfinite cells occurred. Total-energy history
differed by `3.31e-11` relative, while mass and gas-mass columns agreed
exactly. The large aggregate field ratio `1.37` belongs to `defect-phi`,
which is only about `4e-19` in absolute field scale. `Lz` again differs by
about 26% relative to its cancellation-dominated reference value, but the
absolute difference `2.16e34` cgs is `3.34e-21` of the whole-domain scale
`M_gas * (6000 au) * sqrt(egas_unit/rho_unit)` for this nonrotating setup.
The first comparator attempt (351720) assumed an FLD HDF output that the
restart schedule did not write; rerun 351721 compared the available full
primitive volume and history. Raw report:
`wor114_results_20261130/unified_restart_xd_351719.json`, SHA-256
`64449fb81e38a7c3227914b6c7d64c133fe0fedc97f05dac77599eecb50bdfbc`.
This is a short same-seed restart screen, not a long scientific evolution.

## Isolated gradient fast-path trial

Commit `7ccff4401` changes only the FLD gradient magnitude call sites and
adds regression tools. The source change is based on the common WOR-187
measured optimization: use a direct square root for ordinary three-component
gradients and the original nested `hypot` for extreme/non-finite inputs.
The measured replay used `sqrt(max(Real)/3)` as its direct-path upper bound.
At three components equal to that rounded bound, their squared sum can
overflow to infinity although nested `hypot` is finite. The integration
commit deliberately lowers the bound by a factor of two. This is a
numeric-safety correction to the measured optimization, so its source is
not byte-identical to that replay.

The standalone C++ reference guard checked 100,000 finite/extreme vectors
against nested `hypot`; maximum relative difference was `2.975e-16` under
GNU double precision. It also checked the exact rounded overflow boundary,
subnormal minimum, maximum, infinity and NaN. A two-rank, two-step periodic
general/ideal MHD+FLD A/B with identical input SHA-256
`a1da62a14f916b5e1ed4e7362f7336e1fb5521369df29092375c56b51eadfb5f`
gave maximum final primitive/FLD field-relative difference `2.076e-16`
(gas pressure); mass and total-energy sums had zero reported change, and
both nonlinear true-residual maxima were `1.041e-12`. Raw field values,
binary hashes and tolerances are in
`wor114_results_20261130/gradient_local_ab.json`.

XD B=0 table-collapse comparisons completed at exit `0:0` as jobs
351787/351788 for the measured exact bound and 351789/351790 for the
corrected bound. The comparison JSON objects are identical after removing
their job IDs. Each A/B used the existing unified source as control, the
same table assets and input, 2 ranks, 120 MeshBlocks, and one step. Both
gradient variants produced the same comparison report: density and all
magnetic fields matched exactly, gas pressure differed by at most
`2.755e-13` and Er by `1.100e-12` relative to their field scales; no
nonfinite cells. Both runs converged in two Newton iterations. The control
and candidate final max nonlinear true residuals were `4.949429e-6` and
`4.949430e-6`. Final mass history matched; total energy differed by
`2.695e-13` relative. The near-zero cancellation-sensitive `Lz` differed by
`3.894e33` cgs (34.6% of its tiny reference value), and is not evidence
of angular-momentum agreement. Raw reports are
`wor114_results_20261130/gradient_b0_351787/comparison.json` and
`wor114_results_20261130/gradient_safe_b0_351789/comparison.json`.
The corrected variant was numerically screened for this short 3D case.
The matched one-node M-test-a timing job **351791** then ran six one-step
table-collapse cases in `base, safe, safe, base, base, safe` order, with the
same input SHA-256 `aad81db8...` and binary SHA-256s `b1138432...`
(control) and `aec85d5d...` (safe gradient). The Athena-reported CPU times
were `[37.525, 37.672, 37.720]` s for control and
`[40.479, 40.159, 40.340]` s for safe gradient. Medians were `37.672`
and `40.340` s, so the candidate was **7.08% slower** in this representative
3D case. Raw paired rows and hashes are in
`wor114_results_20261130/gradient_timing_351791/`. This is a one-node,
one-step experiment, not a large-scale scaling result. Given its consistent
slowdown, the gradient fast path is **not adopted** into the publication
source; the isolated trial commit remains reachable for future sample-specific
study.

Revert commit `9e6d5d262` restores the three production source files;
the current local `src/` tree is `51029fd0844e31b138b5c2219e3b6ac7daa324c6`.
Its only difference from the earlier XD-screened `fd86c4bc...` source tree
is the test-only `nrfld_performance` pgen change described above. The
standalone guard and A/B runner remain available in trial commit
`7ccff4401`, while the raw local A/B JSON remains in this branch.

## Remaining decisions

Source-only review of the WOR-187 table-free sample against the pinned
review tree found 50 differing non-generated source files. Many differences
are **reverse removals or unrelated high-order/RSG edits** in
`bvals/`, `hydro/calculate_fluxes.cpp`, `multigrid/`, `mesh/mesh.cpp`, and
`task_list/time_integrator.cpp`; the sample also has its own performance
pgen. This cannot be treated as a 50-file patch to apply to the paper tree.
After the two isolated commits, the unified source still differs from the
sample in 51 files, from measured collapse in 15, and from measured
convection in 36. Counts include absent/present files but exclude generated
`defs.hpp`. The larger sample difference after integration reflects the
case-specific MHD and table changes, not a regression verdict. Each
remaining numerical unit needs a hunk-level adoption decision and its own
accuracy/performance gate. The measured WOR-187 binaries retain separate
source hashes and their plotted speed is not yet a timing of this branch.

* The publication first-core table-EOS pgen explicitly aborts when
  `problem/enable_magnetic_field=true`; its current supported input has B=0
  by design. The periodic general/ideal MHD regression above exercises the
  magnetic-energy correction within its supported scope. Table-MHD needs a
  dedicated pilot, matched field/restart gate, and a separate scope decision
  before it can be claimed for the publication source.
* Keep sample-only solver/tolerance experiments separate. No WOR-187 timing
  number is assigned to this unified tree until its own fixed-condition
  performance run is measured.
* The measured replay also shortcuts several `long double` operations in
  `RadFLD::EvaluateClosure`. That is a separate floating-point change, not
  part of the rejected gradient trial. Keep the current closure in the
  publication candidate until an isolated extreme-input, 3D field and
  paired-time gate establishes both numerical behavior and useful speed.
* Review and isolate the next optimizer units (MG predictor/smoother, MPI
  reductions) individually; retain FMG/MGI 2+2 as the table-free baseline.
