# Ideal-gas FLD cost regression: controlled diagnosis

## Finding and correction

The final-source ideal-gas ratio of 16.37× at one rank is a real performance
regression relative to the older *ideal-gas* benchmark. Comparing it only
with the old table-EOS benchmark was incomplete. Old WOR-183 job 350599
measured MHD 0.122868 s/step and MHD+FLD 0.564054 s/step (4.591×); final
job 356852 measured 0.110443 and 1.808262 s/step (16.373×). The MHD
baseline is similar; the implicit FLD phase rose from 0.282274 to 1.464344
s/step. Explicit work remained similar: 0.277807 versus 0.294513 s/step.
These historical jobs differ in node sharing and run options, so the paired
experiment below is the stronger source comparison.

## Same-input, same-node A/B experiment

Job 356929 ran old WOR-183 and pinned final-source executables on the same
XD2000 M-debug node, one rank with core binding. Both use the byte-identical
PGen (SHA-256 `8bd1437a0ddd7dbee09782837b199603ba714a8cb496da0bfc41ba474e6adfc5`),
old input, `mpiicpx -O3 -std=c++11 -ipo -xhost -qopenmp-simd`, double
precision, HLLD-FLD, fixed `dt=1e-4`, 15 timed steps after one warm-up and
the same `jacobi-rb` smoother and FGMRES restart 10. Three independent
processes per case passed the convergence and timing gates. Initial
primitive fluid fields, magnetic fields and coordinates were bitwise
identical. Every case had 15 converged Newton steps, 106 FGMRES iterations
over the window, true linear residual below `3.91e-9`, nonlinear max
residual below `1.18e-10` and no backup event. Full results are in
`ideal_old_final_ab_summary.json`.

| Code/setting | Wall s/step | Explicit s/step | Implicit FLD s/step |
| :--- | ---: | ---: | ---: |
| Final, jacobi-rb, restart 10 | 1.880043 | 0.295247 | 1.535392 |
| Old, jacobi-rb, restart 10 | 0.509867 | 0.253606 | 0.252564 |
| Old, historical rb-inplace, restart 10 | 0.502943 | 0.252381 | 0.246886 |
| Old, historical rb-inplace, restart 20 | 0.504879 | 0.252836 | 0.248568 |

The final implicit phase is **6.08×** the matched old phase. Changing the
old smoother or restart setting accounts for only about 2%, and solver
iteration work is identical. Tolerance relaxation, Krylov counts, PGen
differences and table lookups do not explain the gap.

## Function-level location

Disposable timed copies of the two builds ran the same input on the same
node (jobs 356932 and 356934). Timers add overhead and include warm-up, so
their absolute times should not replace production measurements. They locate
the extra work:

| Function | Old inclusive seconds | Final inclusive seconds | Calls |
| :--- | ---: | ---: | ---: |
| Newton solve | 4.387 | 26.702 | 17 |
| Coefficient update | 0.238 | 7.760 | 34 |
| One-time face coefficient setup | 0.380 | 2.932 | 17 |
| Defect | 0.169 | 7.631 | 34 |
| Newton norm | 0.182 | 7.647 | 34 |
| FGMRES | 3.289 | 8.048 | 17 |
| Schur matvec | 0.420 | 5.476 | 143 |
| MG V-cycles | 1.861 | 1.752 | 126 |
| MG smoothing | 1.383 | 1.421 | 6048 |

These timers overlap and must not be summed. MG work is nearly unchanged;
the added time is in nonlinear coefficients/defects and the Schur operator.

The final `CalculateCoefficients` and `CalculateDefect` call
`NRFLD::CenteredInterfaceFaceTerm` for each face in each cell. That helper
calls `NRFLDPrototype::CenteredFaceTrial()`, which enters `SharedCoeff()`,
`Enabled()` and repeated `getenv` lookups. The Schur operator also calls
`CenteredFaceTrial()` in its innermost cell loop. For this periodic
benchmark, the logged interface path is `legacy` and the predicate is
always false. This is the principal avoidable overhead.

Job 356935 tested the hypothesis in a **disposable diagnostic copy** of
the final source by forcing that already-false predicate to `false`. The
paper source and publication binaries were untouched. Wall time fell from
about 1.889 to 0.689 s/step in the matched instrumented runs, and
`NewtonSolve` from 26.702 to 6.134 s over 17 calls. Coefficient update
fell 7.760→0.295 s, defect 7.631→0.142 s, Newton norm 7.647→0.157 s,
and Schur matvec 5.476→0.422 s. The guarded run retained one converged
Newton update per step and the same 106 measured FGMRES iterations. Its
true linear and nonlinear residuals stayed below the strict targets.
The one-time face setup has a second repeated runtime predicate:
`NRFLDPrototype::SeriesResistance()` inside the face-opacity lambda.
Diagnostic job 356936 forced this already-false legacy-mode predicate to
`false` in a separate disposable copy. The one-time face setup fell from
2.932 to 0.886 s over 17 calls; the Schur matvec remained 5.378 s and
Newton solve remained 24.187 s, consistent with an independent, smaller
cost. The remaining difference from the old 0.380 s face setup can include
closure arithmetic and checks; this probe does not isolate them. These
diagnostic binaries are **not** used in Figure 11 or Table 1.

Combined disposable probe 356939 forced **both** already-false predicates
to `false`. Its instrumented implicit phase was 0.251 s/step versus
0.247 s/step in the old `rb-inplace` run and 0.253 s/step in the old
`jacobi-rb` run. `NewtonSolve` was 4.422 s over 17 calls, versus 4.387 s
in the old timed build; measured Newton/FGMRES counts and strict residuals
were unchanged. This near-recovery in an independent combined probe is
strong evidence that the two runtime checks explain almost all of the
*implicit* performance regression for this legacy-mode benchmark. The
overall wall time was 0.592 s/step, still above the old 0.50–0.51 s/step
because the final explicit phase is also modestly slower. The combined
probe does not establish a general fix for prototype/AMR modes.

## Relation to the table-EOS cost table

The matched final-source table-EOS/opacity benchmark completed separately
in job 356917, with 5.781× and 5.300× MHD+FLD/MHD ratios at one and eight
ranks. Those are valid measurements of the *frozen* code but should be
interpreted alongside this ideal-gas regression. A near-5× table-EOS ratio
does not show that the final implicit solver preserved its old ideal-gas
performance: the physical and EOS cost balance differs. No measured value
was extrapolated or replaced by a diagnostic build. A general fix needs a
separate source change and numerical validation; it is outside this
immutable-source paper benchmark.
