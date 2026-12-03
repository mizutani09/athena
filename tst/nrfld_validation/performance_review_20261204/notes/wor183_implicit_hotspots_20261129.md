# WOR-183: implicit-solver internal timing (29 November 2026)

These are disposable, source-matched 3-D convection and protostellar-collapse
restarts on XD2000. The timing instrumentation is in isolated remote source
copies; the physics code and compile options are otherwise frozen. The local
reproducer is `wor183_instrument_implicit.py`. Timers use per-rank wall time
and print at exit. Every number below is the median across ranks for the
*whole profiled run*, including the unmeasured first cycle. Parent and child
times overlap and must not be added. Instrumentation itself affects wall time;
use the original performance JSON for production speed ratios.

## Convection, 112 ranks, 30 cycles

Jobs 351145, 351149, and 351153 progressively instrumented the same
3-D restart and the MGI-first, FGMRES `1e-5`, weight-0.50 configuration.
Job 351153 completed with maximum true residual `4.94e-6` and
3.586 Newton iterations per measured step. Its per-rank medians were:

| Inclusive process | Seconds/run | Relation |
| --- | ---: | --- |
| Newton solve | 36.09 | Parent |
| Newton trial/update (`SolveOneCycle`) | 30.37 | Child of Newton solve |
| Linear solve | 26.86 | Child of Newton trial/update |
| FGMRES | 18.94 | Child of linear solve; 77 calls |
| MG V-cycle | 17.07 | 338 calls; includes predictor and FGMRES preconditioning |
| FGMRES MG preconditioner | 15.51 | Child of FGMRES; 308 calls |
| Downward MG step | 9.20 | Children of MG V-cycle; 2366 calls |
| Upward MG step | 7.85 | Children of MG V-cycle; 2366 calls |
| Newton defect norm | 4.44 | Includes local defect and collective/arrival wait |
| Boundary receive routine | 6.14 | All contexts; 5.09 million calls, many unsuccessful polls |
| Boundary send routine | 4.10 | All contexts; 0.263 million calls |
| Fine-grid smoother kernel | 3.72 | 0.987 million calls |
| MG setup | 3.12 | 107 calls |
| FGMRES operator | 1.51 | 385 calls |
| NR-FLD nonlinear defect kernel | 1.43 | All contexts |
| NR-FLD coefficient kernel | 1.28 | All contexts |
| Cell restriction / prolongation | 0.44 / 0.08 | All contexts |

The boundary routines also run during setup and FGMRES operator calls;
their totals are **not** a partition of the V-cycle. A failed receive poll
returns to Athena++'s task loop, so `ReceiveMultigridBoundaryBuffers` time
is not a measurement of network latency. The 5.09 million calls per rank
identify task polling and boundary progress as the best next target to
separate further. The fine-grid arithmetic smoother and cell transfer
kernels are much smaller than the complete V-cycle.

The uninstrumented 560-rank baseline job 351083 used about 0.4805 s/step
on its max rank. Across ranks in repetition 0, median per-step phases were
0.2992 s FLD solve, 0.0917 explicit integration, 0.0158 FLD prepare,
0.0158 FLD finish, 0.0248 AMR, and 0.0326 other. Those phase times include
rank waiting and should not be summed with MPI Allreduce timers. The
M-large-a profile job 351146 was canceled at the user's request to use
M-test-a. The replacement five-node M-test-a job 351160 completed:
per-rank median Newton solve was `9.345` s/run, MG V-cycle `4.923`,
FGMRES MG preconditioning `4.476`, Newton defect norm `1.733`, MG setup
`0.919`, and the fine-grid smoother kernel only `0.640`. This confirms
the 112-rank ranking: the V-cycle remains the main measured child and
its local smoother arithmetic is a minority. Job 351160 retained 3.586
Newton iterations/step and maximum true residual `4.94363e-6`.

## Protostellar collapse, 64 ranks, 10 cycles

Job 351151 used the frozen 3-D restart with the MGI-first policy. It
completed with three Newton iterations per measured step and maximum true
residual `2.0343e-7`. Per-rank median inclusive times were:

| Process | Seconds/run |
| --- | ---: |
| Newton solve | 84.36 |
| Newton trial/update | 75.68 |
| Linear solve | 60.01 |
| FGMRES | 54.03 |
| FGMRES operator | 31.23 |
| MG V-cycle | 26.24 |
| FGMRES MG preconditioner | 17.33 |
| MG downward/upward steps | 13.77 / 12.53 |
| Newton defect norm | 4.99 |
| NR-FLD coefficient/defect kernels | 3.30 / 3.30 |
| MG setup | 2.10 |
| Fine-grid smoother kernel | 1.02 |

Thus the leading *measured* collapse FGMRES child is the matrix-vector
operator, whereas the leading convection FGMRES child is MG preconditioning.
The operator contains correction loading, a correction-face synchronization,
and the local stencil. Job 351155 completed that split on the same restart:
the operator median was `31.24` s/run; the local cell matvec took `24.45`
s, face-moment synchronization `5.12` s, and correction loading `1.94` s
across all its calls (including 20 calls outside the operator). Thus the
local stencil/centered-face arithmetic is the leading collapse target.
This run retained three Newton iterations per measured step and a maximum
true residual of `2.0343e-7`.

## Candidate order from these data

1. Convection: measure successful versus unsuccessful boundary receives and
   task-loop retries by MG level and rank. Test less frequent failed polling
   or better progress ordering only after confirming no lost MPI progress;
   gate on five-node wall time, true residual, conservation, and rank spread.
2. Convection: inspect MG boundary-buffer packing and send frequency, then
   try message coalescing or avoiding repeated fine-level ghost refreshes
   only where dependency analysis proves identical inputs. Keep FMG/MGI 2+2
   cycle counts fixed for the table-free comparison.
3. Collapse: optimize the local FGMRES centered-face matvec first. It takes
   about 24.45 of 31.24 operator seconds in the profiled run. Vectorize or
   hoist repeated centered-face terms only if the conservative interface
   operator, true residual, and saved fields remain unchanged. The
   face-moment synchronization is the next measured child at 5.12 s.
4. Both: MG setup and Newton defect-norm synchronization are secondary but
   still measurable. Keep rank-arrival imbalance separate from network time.

All proposals require an isolated A/B build and full 3-D field,
conservation, and true-residual checks before promotion.

## Follow-up A/B candidates on M-test-a

The user requested the measured targets be tested on M-test-a. The
five-node profile job 351160 completed there; the older M-large-a
job 351146 was canceled. Two independent source-matched candidates are
under test:

* `src/bvals/cc/mg/bvals_mg.cpp`: the guarded
  `NRFLD_MG_SKIP_IPROBE` path omits the unneeded `MPI_Iprobe` just before
  `MPI_Test` on an already posted receive. The
  [MPI progress guidance](https://mpi-performance-guidelines.github.io/progress)
  identifies `MPI_Test` as a progress call. MPI progress still occurs in
  `MPI_Test`; the A/B run must verify that Intel MPI actually completes
  the same traffic. The frozen convection copy is
  `source_convection_noiprobe_20261129`. Job 351168 completed two paired
  112-rank runs: control 1.942525/1.922098 versus candidate
  2.083192/2.163198 s/step. The candidate is **9.88% slower** by median;
  both pairs regress. Newton iteration counts and maximum true residuals
  were essentially unchanged. The planned five-node job 351169 was
  canceled after this clear two-pair regression to give the promising
  collapse candidate queue priority. A follow-up candidate calls `MPI_Iprobe` at most once per
  receive-routine invocation while keeping `MPI_Test` per neighbor; jobs
  351173/351174 test 112/560 ranks. Job 351173 completed two 112-rank
  pairs: control 1.942626/1.968653 versus candidate
  2.017472/1.942389 s/step. The median candidate is 1.24% slower,
  with paired directions disagreeing; there is no stable one-node gain.
  Job 351174 completed two five-node, 560-rank pairs: control
  0.485323/0.477579 versus candidate 0.502200/0.505549 s/step.
  The candidate is **4.66% slower** by median, and both pairs regress.
  Newton iterations (3.5862/step), Allreduce calls (59.55/step), and
  maximum true residual (about 4.94363e-6) remain essentially unchanged.
  Neither Iprobe candidate should be enabled for performance.
* `wor183_matvecfacefast_candidate.patch`: in the frozen collapse
  FGMRES centered-face matvec, use the original direct face term for
  same-level/interior faces and call the AMR interface correction only
  where the face touches a coarser or finer neighbor. The direct term
  retains the original `Real` arithmetic before its conversion to
  `long double`. Job 351166 completed two paired 64-rank, ten-cycle runs:
  control 9.210355/9.451729 versus candidate 7.379570/7.192238 s/step.
  The median is **21.92% faster**, and each pair improves by about 21.9%.
  All runs used three Newton iterations/step and maximum true residuals
  near 2.0342912e-7. Full-field job 351170 completed on the same 3-D
  restart. Both saved FLD fields were bitwise identical; the saved
  primitive hydro field differed only in `hydro`, by `5.82e-11` absolute
  or `8.65e-8` relative to that component's scale (component 11);
  all other hydro components matched exactly. History columns 0–18
  differed by at most `2.09e-11` relative to column scale. Column 23 had
  a `1.55%` relative difference, but its absolute difference was only
  `1.14e-11` on a nearly cancelling `7.34e-10` quantity. The output
  comparison is at
  `/work/mizutaniks/wor183/runs/application_mgfast_screen_351170/`.
  Job 351176 completed two 224-rank/two-node pairs on M-test-a:
  control 2.974634/2.953544 versus candidate 2.597135/2.303042
  s/step, **17.34% faster** by median; both pairs improved, with
  three Newton iterations/step and maximum true residuals still near
  2.0342911e-7. Job 351171 completed two 560-rank/five-node pairs on
  M-test-a: control 1.490939/1.512426 versus candidate
  1.213466/1.214194 s/step, **19.17% faster** by median; both pairs
  improved. All runs retained three Newton iterations/step,
  120 Allreduce calls/step, and maximum true residual near 2.0342912e-7.
  This candidate is a patch against the frozen
  conservative collapse source and is not yet merged into the current
  local tree, which has a different source composition.

Frozen XD binary SHA-256 values: collapse control
`68507e8d296ceaad3a75fee6a8489d11dd3519ff8f79a1bec465c2ddc2bcd20d`,
collapse face-fast
`ac81db88f90f26846c751bc34f1cdf1f2484fc47d20caea9fef8628a844ee97f`;
convection control
`ba4ea11b7288bfdf837678fda849581805924f22f88ae1f593cc1e9748c5ff72`,
no-Iprobe
`25fa91430201904c1e74eddeb39c7cca99ae58548539e2aab62e6036d7708538`,
and single-Iprobe
`d55e0159ef5667253e014fc16f80b8ce8967d444dfb17a90aafa767f0eecc0ad`.
