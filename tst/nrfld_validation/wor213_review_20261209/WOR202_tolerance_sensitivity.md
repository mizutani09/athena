# WOR-202: native Newton–FGMRES tolerance audit and sensitivity

Status: source audit and two independent tolerance sweeps completed on the
fixed production solver. The one-step Mach-5 shock probe is deliberately
short; it is a nonlinear convergence check, not a shock-structure result.

## Stopping equations and source references

For a cell, with \(e\) gas internal energy, \(E\) radiation energy, old
values carrying superscript 0, \(S=c\sigma_P(a_rT^4-E)\), \(D\) the
discrete flux divergence and \(M\) the mixed-frame drift, the nonlinear
equations evaluated by the solver are

\[
F_g=(e-e^0)+\Delta t(S-M),\qquad
F_r=(E-E^0)-\Delta t(S+D-M).
\]

The coupled basis uses \(F_g\) and
\(F_{tot}=F_g+F_r=(e-e^0)+(E-E^0)-\Delta tD\).
This avoids cancellation of a large stiff source in the energy row.
At each cell, the ordinary dimensionless gas residual is
\(r_g=F_g/s_g\), where
\(s_g=\max(|e-e^0|+\Delta t(|S|+|M|),|e|,|e^0|,10^{-30})\).
The coupled total-energy residual is \(r_t=F_{tot}/s_t\), where
\(s_t=\max(|e-e^0|+|E-E^0|+\Delta t|D|,
|e+E|,|e^0+E^0|,10^{-30})\).
The radiation-only row instead uses \(F_r/s_r\), with a local transient,
source, diffusion and state scale. These formulas are in
`src/nr_multigrid/NRFLD.cpp:1740-1940`. If backward-error convergence is
explicitly selected or entered through a stagnation retry, the code also
uses a bounded state or matrix backward error and an absolute diffusion
row-sum scale. Gas floors are treated as a projected lower bound. These
modified residuals must be identified when interpreting retry logs.

The global \(L_2\) norm is
\([V^{-1}\sum_i V_i(r_{g,i}^2+r_{t,i}^2)]^{1/2}\)
in coupled mode; the global max norm is
\(\max_i(|r_{g,i}|,|r_{t,i}|)\).
Both must be at most `nr_threshold` for ordinary acceptance. The sums and
maxima are reduced across MPI ranks. `nr_threshold=0` requests an automatic
\(64\epsilon_{machine}\) stop. See
`src/newton_raphson/Newton_Raphson_driver.cpp:1249-1355` and `:663-685`.
The FGMRES report is the **true** relative linear residual
\(\|b-A\delta\|_2/\|b\|_2\), recalculated after updating the correction,
not only the projected Hessenberg estimate. See
`src/linear_solver/schur_native_fgmres.cpp:305-331,425-460`.

Pseudocode for the accepted implicit step:

```text
assemble state and normalized gas + total-energy defects
while combined L2 or max defect exceeds Newton target:
    assemble coupled Jacobian and Schur complement
    solve Schur correction with native FGMRES + MG V-cycle preconditioner
    recompute true b-A*delta residual; require linear target or an explicit gate
    apply radiation and local gas corrections with backtracking/floor bounds
    recompute global gas and total-energy residuals across all blocks/ranks
    accept a finite trial if converged or L2 merit decreases beyond roundoff
    otherwise backtrack, retry an allowed operator, or report failure
commit only an accepted state; otherwise abort by default
```

The local gas correction, including optional exact local root solve, is
implemented in `src/nr_multigrid/NRFLD.cpp:2082-2232`; global defect
re-evaluation follows every trial in
`src/newton_raphson/Newton_Raphson_driver.cpp:720-761`. The exact local
gas solve default is **off**. The default failure policy is `abort`; the
optional `warn_keep_old` rolls back the rejected implicit iterate and skips
that update (`NRFLD.cpp:220-246`, driver `:1105-1130`). Optional relaxed
Newton acceptance requires both explicit `nr_accept_l2_threshold` and
`nr_accept_max_threshold`; neither is set in these runs. The backward-error
stagnation retry is enabled by default and requires a separate raw
total-energy/positivity gate (`NRFLD.cpp:655-790`, driver `:489-548,1030-1055`).
The optional inexact FGMRES acceptance requires an environment cap greater
than its target and no larger than \(10^{-6}\), plus a checked true residual;
that cap was **not** set here. The optional precision-floor and roundoff
gates are separately reported in each linear log (`schur_native_fgmres.cpp:
330-460`).

## Matched tests

The full coupled RMHD wave uses the WOR-214 verification binary
SHA-256 `f05f0cc53d3d9f5e992545584f8d365bbbc4257cfd7b03d90d3974401ab499b5`
and 16×8×8 periodic cells, with the same source state, mesh, time and
physical coefficients in every run. The adoption baseline is
`nr_threshold=fgmres_threshold=1e-8`; the strict comparison is `1e-10`.
Newton and FGMRES thresholds were then changed **one at a time**. All six
runs reach \(t=0.1360978505\), retain positive gas/radiation energies,
and conserve total energy with relative drift below \(8\times10^{-16}\).
The baseline versus strict final primitive and radiation L-infinity
differences are \(4.90\times10^{-14}\) and \(5.40\times10^{-14}\).
The strict Newton target increases total iterations from 22 to 47 and
triggers two backward-error retries; their gates accept. Changing only the
linear tolerance between \(10^{-6}\) and \(10^{-10}\) leaves the final field
unchanged at the stored precision because the achieved true linear residual
is already below \(3.2\times10^{-11}\). The sub-second wall timings are
pilot diagnostics, not performance benchmark ratios.

The representative Mach-5 radiative shock uses the original physical
initial state and material parameters in
`inputs/radiation/athinput.nrfld_radiative_shock_mach5`, resized to a
quasi-1D 128×4×4 grid with cubic cells and 4³ blocks. It advances **one
identical initial time step** to \(t=1.9909853276\times10^{-5}\) using
native FGMRES+MG. This is a short difficult nonlinear probe, not the
steady shock used in the paper. The source is the fixed production solver
with the stock shock pgen; binary SHA-256
`6356ac472e70c46f8b7683053234989e42088166b64be7e01ac7a629f602e0de`.
The shock input's adopted threshold is \(10^{-12}\); strict is
\(10^{-13}\), and loose is \(10^{-10}\). The baseline uses 46 FGMRES
iterations over five Newton iterations, with worst true linear residual
\(8.07\times10^{-13}\) and nonlinear max residual
\(6.70\times10^{-16}\). Tightening only FGMRES to \(10^{-13}\) uses 50
linear iterations; loosening it to \(10^{-10}\) uses 40. All final physical
fields agree with the strict run to about \(3.41\times10^{-13}\) absolute
in the saved radiation diagnostic and \(2.78\times10^{-17}\) in the saved
primitive field. Density, pressure and radiation energy remain positive;
no retry is recorded. This open-boundary one-step shock has no high
precision boundary-energy ledger, so we do not claim closed-box energy
conservation from its rounded history values.

`tolerance_wave_summary.csv` and `tolerance_shock_summary.csv` give every
measured residual, iteration count, physical-field L1/L-infinity difference
and wall time. The manifests record exact commands/input/binary hashes.
Raw logs, HDF and histories are in
`/home/kosuke/simulation/wor213_runs_20261209/tolerance_wave_sweep` and
`/home/kosuke/simulation/wor213_runs_20261209/tolerance_shock_final`.

Paper adoption: the equations, norm definition, acceptance logic and
wave/shock sensitivity are suitable for the Methods or supplement.
The shock result validates one initial step only and does not replace the
full shock verification. The production solver and defaults were not edited.
