# WOR-240: implicit mixed-frame face opacity ratio

## Scope and provenance

This is a diagnostic comparison on an independent branch, based on publication
commit `54494e9ee31c8abf87e2a7b9429748516383dd5d` and original `src/`
tree `62db17d416cd7f2e733b134d95f939a7c33746cf`. Only the implicit
mixed-frame face drift coefficient is selectable at compile time. The default
selection is the original method A, including its original multiplication
order and transparent-limit closure. The source changes do not alter the
published code, its default settings, the paper, the limiter, diffusion,
explicit update, cell energy exchange, or nonlinear/linear tolerances.
The tested diagnostic source is commit
`fd82de527a23b4b8bc48048fe3a5ce7add73dfaf`, with `src/` tree
`8bca0ea773f7493752a2b796787d9091d98e185a`. A documentation-only
follow-up commit does not modify that source tree.

For `P=σ_P`, `R=σ_R`, and `G(X)=min(A(X),max(H(X),4/(3Δx)))`, where A and H
are arithmetic and harmonic means, respectively, the tested ratios are:

| Scheme | Face ratio | Interpretation |
| --- | --- | --- |
| A | `A(P)/G(R)` | Existing publication method |
| B | `G(P)/G(R)` | Same surface formula separately on P and R |
| C | `A(P/R)` | Cell ratio first, then arithmetic face average |

The full solver calls one shared helper for x/y/z and stores the drift in
`mixed_drift_`; residual, Jacobian-vector product, and Schur coefficients use
this same stored array. Build records are `results/build_*_final.log`, and
the exact commands, input copies, binary SHA-256 hashes, status, and raw paths
are indexed in `results/run_manifest.csv`. Three final diagnostic binaries
have SHA-256 A `0b0d938b4a2c7ded8ad19115b7c635e8647b36d636a2310beb3808c5b96bb1a9`,
B `58716829921bf8d5ff7caf7bad173f73456b7632df38599f60a3616337096bdf`,
and C `886ff75a29ebd80ea5eaa74d8cbca5c46fbc92942aa6f747413be2f092a95d80`.
The unqualified helper build produces byte-identical `face_default.csv` and
`face_0.csv`, confirming that the diagnostic default selects A.

## One-face and transparent-limit checks

The actual helper reproduces all four WOR-240 expected values to floating
roundoff: A=(2,25/9,15/4,20/9), B=(2,1,27/20,5/3),
C=(2,1,2,4/3). Reversing left/right leaves the coefficient unchanged;
reversing velocity changes its sign; zero velocity or zero radiation gradient
gives zero correction. Fixed-coefficient residual derivatives agree with
finite differences to below 1e-9. The full coupled Jacobian check in the
steep opacity case shows relative differences decreasing from about 1e-4 to
1e-6 as the perturbation is reduced from 1e-4 to 1e-6, as expected for a
first-order finite-difference diagnostic. See `results/face_{0,1,2}.csv` and
the three `jacobian_opaque_variable_n64_*` raw logs.
The third row has constant cell ratio P/R=2, but B yields 1.35 because the
surface cap acts separately on P and R. Thus applying the same surface
formula to both opacities does not in general preserve a constant ratio.

### Physical interpretation of the face coefficient

The continuous mixed-frame work contains `2 lambda (P/R) v.grad(E)`
(Krumholz et al. 2007, equations 47–48,
https://www.mso.anu.edu.au/~krumholz/publications/2007/krumholz07d.pdf).
Writing the FLD flux as `F=-c lambda/R grad(E)` gives the equivalent
`-2 P v.F/c`. In the code, the discrete diffusion flux uses
`F_f=-c lambda/G(R) delta(E)/dx`. Therefore A, B, and C can also be read
as using effective Planck coefficients `A(P)`, `G(P)`, and
`G(R)*A(P/R)` with that same discrete flux. This explains why A's
effective *ratio* can exceed both neighboring material ratios; it does
not alone prove that the work term is unphysical. Conversely, conservation
and a small evolved-field difference do not prove that A is the physically
best face quadrature.

The constant-ratio invariant is a concrete unresolved issue for a sharp
opacity transition. With `(P_L,P_R)=(1,9)` and `(R_L,R_R)=(0.5,4.5)`,
both cells have `P/R=2`, yet the face ratios are A `3.75`, B `1.35`, and C
`2`. With `P=R=(1,9)`, they are A `25/9`, B `1`, and C `1`. Thus A and B
do not preserve a constant constitutive ratio at an underresolved jump.
For constant velocity, fixed limiter, and constant material ratio `q`, the
exact work integral across a center-to-center link is
`2 lambda v q (E_R-E_L)`. In the first example, using the unit test's
`v=0.7`, `lambda=1/3`, and `E_R-E_L=1`, the exact value is `0.933333`;
the actual helper gives A `1.75`, B `0.63`, and C `0.933333`.
This is a genuine local physical consistency failure of A and B for an
unresolved opacity change, even though all three converge for smooth
opacities and the full-field differences measured here are small.
The surface opacity rule `G` was adopted for diffusion; applying it to the
Planck opacity or combining it with an independently averaged Planck
opacity does not by itself establish the correct quadrature for the local
mixed-frame work. A resolved interface or a manufactured full-equation
reference is needed to decide that physical question. The smooth-field
tests establish convergence where the opacities are regular, but they do
not settle the interface limit.

The zero-opacity experiment is separate from the positive-opacity accuracy
comparison. At `R_L=R_R=0`, and with one-sided zero R, A and B retain finite
mixed drift through the existing safe `λ/R` closure, whereas C evaluates an
undefined `0/0` or `P/0` and produces NaN. The solver's finite-value guard
would stop such a run. No arbitrary opacity floor was added. See
`results/transparent_{0,1,2}.csv`.

## Smooth analytical face fields

The periodic analytical field uses `E=1+0.2 sin(2πx+0.37)`,
`R=σ0 exp(a sin(2πx))`, and `P=qR`, with q=1, 2, or
`1+0.5 cos(2πx)`. Cell P, R, and E are independently integrated with
32-point Gauss–Legendre quadrature. The compiled helper's face ratio and
`2λv q ∂xE` are compared with continuous face values for N=32–512,
σ0=0.1,100,1000, a=1,4, and fixed or variable Levermore–Pomraning λ.

All three methods approach the analytical face term at roughly second order
in smooth regions. At `a=4`, `σ0=1000`, variable q and variable λ, N=512,
the absolute L1 face-term errors are A `1.12e-5`, B `3.00e-6`, and C
`8.72e-7`; the N=256→512 measured orders are 2.31, 1.92, and 2.00.
Apparent deviations from order two for A/B coincide with changes in the
surface-formula branch as Δx changes. C has the smallest face-ratio L1 error
in all 180 analytical configurations and smallest face-term L1 in 176/180.
For constant q=2 at `a=4`, `σ0=1000`, N=512, C preserves q to roundoff,
while A and B have mean absolute ratio errors `3.36e-4` and `6.80e-5`.
The analytical test establishes face consistency, not the error of a full
time-dependent PDE solution. See `results/smooth_metrics_a{1,4}.csv` and
`results/smooth_convergence_a{1,4}.pdf`.

## Evolving opacity-transition pulse

The diagnostic PGen has a positive radiation pulse in a periodic box with a
stationary prescribed Gaussian opacity bump. The base run uses q near 2–2.5,
opacity contrast 100, RK2, fixed λ=1/3, FGMRES+one MG V-cycle, FGMRES
threshold 1e-8 and restart 20, Newton threshold 1e-9, 8³ MeshBlocks, and
`t=3` code units. The physical length unit is 1 cm; `t=3` corresponds to
approximately 1.59e-7 s. The base velocity is `1e6 cm/s`. An independent
high-velocity family uses `1e8 cm/s` (`v/c≈0.0033`). Both are nonrelativistic.
Additional series vary opacity normalization, limiter, q contrast, CFL,
resolution, and final time. Every A/B/C comparison keeps these choices
identical across methods. The q=1–20 family with opacity contrast 1000 is a
numerical stress test, not a tabulated material law.

| Family | v₀ [cm/s] | opacity coefficient | contrast | q profile | CFL | t end [code] | Nₓ |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `variable` | 1e6 | 0.01 | 100 | 2+0.5 Gaussian | 0.01 | 3 | 64–512 |
| `thick_variable` | 1e6 | 0.1 | 100 | 2+0.5 Gaussian | 0.005 | 3 | 64–512 |
| `opaque_variable` | 1e6 | 10 | 100 | 2+0.5 Gaussian | 0.01 | 3 | 64–512 |
| `q_stress20` | 1e6 | 0.01 | 1000 | 1+19 Gaussian | 0.002 | 3 | 64–256 |
| `long_variable` | 1e6 | 0.01 | 1000 | 2+0.5 Gaussian | 0.01 | 30 | 64–256 |
| `high_v_variable` | 1e8 | 0.01 | 100 | 2+0.5 Gaussian | 0.01 | 3 | 64–512 |
| `high_v_q_stress20` | 1e8 | 0.01 | 1000 | 1+19 Gaussian | 0.002 | 3 | 64–256 |

The opacity coefficient is the PGen's mass coefficient in cm²/g; R equals
that coefficient times gas density and the prescribed spatial contrast.
The q profile multiplies R to form P. The exact Gaussian widths and all
per-run overrides are in `results/run_manifest.csv` and the input files.

On the *same archived numerical field* at q≈1–17.8 and N64, the largest face
ratio is A `61.99`, B/C `17.77`. At N128 the maxima are A `19.93`, B/C
`19.42`; at N256 all three have maximum `19.85`. The coarse-grid A spike
comes from an arithmetic P over a surface-formula R at the sharp transition.
For N64, the spatial integral of the *absolute face mixed term* is A
`5.08e22`, B `7.21e21`, C `1.18e22` erg cm⁻² s⁻¹. This is a
coefficient/term difference; it must not be read as the
global energy-budget difference. See `results/face_field_metrics.csv`, the
per-face `results/face_field_q_stress20_n64_A.csv`, and the corresponding PDF.

The actual one-step solver ledger at N64, opacity normalization 10, gives
integrated absolute mixed terms A `356.47`, B `264.34`, C `268.90` in code
ledger units, while the signed gas/radiation pair balances exactly in the
printed precision. This confirms that the alternative coefficients enter the
production residual path. In the high-velocity q≈1–20 stress case, the same
ledger gives absolute mixed terms A `34993.30`, B `4937.33`, C `8046.35`;
the paired signed gas terms are `69.27`, `5.37`, `9.38`, respectively, and
each printed gas/radiation pair balance is zero. See
`results/one_step_ledger_opaque.csv` and
`results/one_step_ledger_high_v_qstress20.csv`.

The low-velocity q≈2–2.5 series at N64 gives `Erad` relative L1 differences
to A of B `9.58e-10` and C `1.57e-10`; the N64 to C-N512 coarse-average
error is `2.48e-3`. With tenfold opacity normalization, B−A/C−A at N64
are `4.46e-9`/`4.19e-9`, versus N64 to C-N512 `1.06e-3`.
With hundredfold normalization, they are `7.55e-10`/`7.06e-10`, versus
`6.91e-3`. For q≈1–20 at N64, B−A/C−A rise to
`5.06e-8`/`3.41e-8`; at N256 they fall to
`5.99e-10`/`4.29e-10`. The t=30 low-velocity series yields N64
B−A/C−A `1.64e-7`/`1.65e-7`, versus N64 to C-N256 `4.65e-3`.
The high-velocity and high-q results are tabulated in
`results/evolution_metrics.csv` and compared with coarse-grid errors in
`results/scheme_vs_discretization.pdf`.

At `v=1e8 cm/s`, the ordinary q≈2–2.5 family has B−A/C−A `Erad`
relative L1 of `8.75e-8`/`7.57e-8` at N64, `9.69e-9`/`3.18e-9` at
N128, and `7.93e-10`/`6.94e-10` at N256. The N64 to C-N512 coarse-average
error is `9.97e-4`, so the full-field method signal is more than four orders
smaller than this resolution difference. With the variable limiter at N64,
B−A/C−A are `1.41e-7`/`7.76e-8`. The high-velocity q≈1–20 N64 case
amplifies B−A/C−A to `4.98e-6`/`3.26e-6`, while N128 reduces them to
`5.01e-7`/`2.95e-7` and N256 to `5.63e-8`/`4.09e-8`.
The maximum pointwise relative N64 differences are `9.73e-6` and
`7.08e-6`. The N64 and N128 A fields differ from the A-N256
coarse average by `4.26e-3` and `1.50e-3`, respectively. Thus even in this
deliberate large-q, high-velocity case, the scheme signal is below the
measured cross-resolution difference by roughly three orders of magnitude.

The matched N128 high-velocity CFL=0.01→0.005 change produces `Erad`
relative L1 `1.68e-4`, far above the A/B/C differences at that grid.
See `results/control_pair_metrics.csv`. The three q≈100 one-step pilots
all fail with Newton backtracking exhaustion at CFL=0.005, and all three
pass at CFL=0.001 and 0.0002. This one-step boundary is shared by the
methods; it does not establish a scheme-specific robustness advantage.

## Boundaries, AMR, conservation, and solver outcomes

Moving the opacity transition from a MeshBlock-8 boundary to the interior of
a MeshBlock-16 changes the final `Erad` profile by at most `1.4e-16`
relative L1. MPI 1, 2, and 4 ranks produce the same saved profile at this
test resolution. Zero-velocity A/B/C outputs differ by at most `2.1e-11`,
consistent with the numerical solver floor; the actual face coefficient
vanishes. See `results/control_pair_metrics.csv`.
This block comparison keeps x spacing and x physics fixed. The current
Newton/MG solver requires logically cubic blocks and physically cubic cells,
so changing the block from 8³ to 16³ also doubles the uniform transverse
domain width; the fields are invariant in those transverse directions.
Attempting to hold the transverse box fixed with 16³ blocks correctly fails
the solver's cubic-cell guard. The matched x-profile result is therefore a
test of x-face block placement in a transversely uniform problem, not a
general arbitrary-aspect-ratio mesh test.

The fixed two-level AMR test has 80 x-leaf cells (48 coarse, 32 fine) and
refinement boundaries at x=±128 cm. Relative `Erad` L1 error against a
uniform finest-grid field coarse-averaged to active leaves is `1.2997e-3`.
B−A and C−A are `2.38e-10` and `3.52e-11` on active leaves. The matched
conservative-interface guard produces identical saved fields for A/B/C in
this low-velocity case. All AMR runs have positive final P, R, E, and gas
pressure; mass and total-energy drift are at roundoff. See
`results/amr_metrics.csv` and `results/amr_interface.pdf`.

At `v=1e8 cm/s`, the same fixed AMR geometry gives B−A/C−A `Erad`
relative L1 `3.71e-8`/`5.19e-9`, versus `1.2855e-3` AMR-to-uniform-fine
error. The two-rank A result is identical to the one-rank saved field. An
explicit conservative-interface A run is also byte-identical in the saved
field to the legacy-interface A run. See `results/amr_interface_high_v.pdf`.
The high-velocity uniform-fine comparator has an energy-integral change of
about `−3.16e-12` for each of A/B/C, while the corresponding AMR leaf
integrals are at roundoff. This small common difference is not resolved into
individual update stages here; it does not distinguish the three face rules.

Across the completed uniform time developments, the final mass and total
energy drifts are at most a few times 1e-15 in the physical integral.
All successful runs have positive saved states and FGMRES true relative
residual below 1e-8. Some deliberately severe or long runs invoke the
publication solver's *backward-error retry* after standard Newton stagnates;
the gate accepts them with raw total residual of order 1e-16. These retries
are counted separately in `results/evolution_metrics.csv` and are identical
across A/B/C at matched settings. There is no inexact FGMRES acceptance in
these runs. The time-development figures and CSV include the output profile
from the common physical end time.

## Cost, decision, and limits

The methods allocate the same solver arrays. B adds a surface-formula
evaluation for P, and C adds two cellwise divisions in face setup; the
matrix dimensions and MG hierarchy do not change. Single-run wall times
under concurrent loads are not used to rank them. Independent-launch
median/range measurements and sampled rank RSS are reported in
`results/benchmark_summary.csv` and `results/benchmark_comparison.pdf`.
For each A/B/C method, five independent two-rank N128 launches follow a
discarded warm-up. In the opaque case, wall medians are A `5.248 s`, B
`5.347 s`, C `5.349 s`; the measured ranges are A `5.146–5.347 s`, B
`5.247–5.348 s`, C `5.246–5.351 s`. Each performs 676 FGMRES iterations
and 338 converged Newton iterations across 169 cycles. In the q≈1–20
stress case, medians are A `18.873 s`, B `19.069 s`, C `18.764 s`, with
ranges `18.263–19.271`, `18.462–19.370`, and `18.466–18.864 s`.
FGMRES totals are 7250/7249/7248 with identical 1104 Newton iterations
and 405 cycles. Median summed rank RSS is 122.8–123.1 MiB across all six
groups. The wall-time ranges overlap and the largest median difference is
about 1.9%, so these tests do not resolve a material cost advantage.

For this fixed publication code, retain A as the default pending a dedicated
physical-interface reference; this is a reproducibility decision, not a
claim that A is the physically optimal face rule. C is the most accurate
face interpolation for the positive smooth analytical tests and exactly
preserves a constant P/R, but it has no defined transparent limit without
a separate physical convention; replacing A with C is not a safe drop-in
change. B often reduces the local ratio error but can still break constant
P/R because the surface cap is applied separately, and its measured full
field advantage is unresolved below much larger grid/time errors. The
existing A formula is intentional, but its sharp-interface physical accuracy
has not been established. Because this study makes no publication-code
change, it does not itself require a paper rerun. This study also cannot
certify that an underresolved opacity interface is insensitive in every
published application. Any future decision to
replace A should specify the transparent limit, exercise variable-opacity
shock/collapse problems, and regenerate affected publication results.
Users applying A near underresolved, strong P/R transitions should inspect
the cell optical depth and face-ratio sensitivity: the coarse-grid q≈1–20
example demonstrates that a local face ratio can overshoot both neighboring
cell ratios even when global conservation remains excellent. This is a
discretization limitation, not a conservation violation.

The published Mach 2/5 radiative-shock PGen assigns spatially constant
inverse-length P and R, and the shock-tube PGen also assigns constant
inverse-length P and R; their face ratio does not exercise this variable-
opacity discrepancy. The first-core input enables mixed-frame terms and a
tabulated opacity, and the convection input uses an opacity table with the
default mixed-frame terms. Those applications can encounter varying P/R and
R across faces. This experiment did not replay their saved physical states,
so it cannot bound their local mixed-work discrepancy or establish that all
published figure values are insensitive. A source-level sensitivity replay
on representative saved states would be the next targeted check before
claiming physical adequacy for such interfaces.

The prescribed opacity is diagnostic. The 3D meshes vary along x only;
y/z call sites were audited but do not receive an independent directional
stress test here. AMR is fixed two-level refinement, without dynamic regrid.
Analytical face tests do not furnish a closed-form full nonlinear FLD
solution. High-resolution simulations are numerical cross-resolution
references, not exact solutions. No XD jobs, production defaults, main
branch, or paper files were changed.

## Reproduction and artifacts

`README.md` gives the build command. Run `python3 smooth_convergence.py` for
the face consistency analysis, `python3 run_matrix.py PRESET` for the time
development families, `python3 analyze_evolution.py`,
`python3 analyze_amr.py`, `python3 analyze_controls.py`,
`python3 analyze_face_fields.py`, and `python3 plot_summary.py` for the
CSV and PDF/PNG figures. Run `python3 benchmark_repeats.py --scenario
opaque --repeats 5` and the same command with `--scenario q_stress20`, then
`python3 analyze_benchmarks.py`. Use `python3 export_manifest.py` last.
All checked-in inputs, scripts, CSV, and figures are under this directory;
raw HDF5, exact per-run input copies, full stdout, and `/usr/bin/time`
resource logs are in `/home/kosuke/simulation/wor240_runs_20261229/`.
