# WOR-216: spatial error budget and targeted refinement placement

Date: 2026-12-12. Isolated branch: `codex/wor216-error-budget-20261212`.
Publication source (`54494e9e`, src tree `62db17d4`), solver defaults, and TeX were not changed. The trial uses the prior isolated source at parent commit `df5d769523f3a7bec7fb0005f0f6adb859214b48`, src tree `bbd3938f223fecc9cb753dbf1e96811da6bb7589`; the XD binary SHA-256 is `71df15ccd5c2c5a0e3bac78ee8968fdd14a01e5450f8411383bc3433a38dfb22`.

## Question and diagnosis

The strongest previous fixed-center SMR stencil reduced local interface error but left the *global* error near the uniform N32 control for a smooth 10x variable-opacity nonlinear FLD wave. Reanalysis against the saved uniform N128 numerical reference found that 95.9% of the best center-SMR volume-integrated absolute error lies in the unrefined outer x quarters. The initial cell-average Er fields agree with the N128 reference to about 2e-15; this is an evolution/discretization effect, not an initial sampling difference in Er. The uniform N32 error itself has 89.7% of its integral in the outer quarters. Saved `sigma_R` averages 2.57 in each outer quarter and 15.03 in each inner quarter, so the larger error correlates with lower extinction and faster radiation diffusion. Correlation does not isolate the term in the nonlinear discrete operator that creates the error. The smooth material coefficient's own grid sampling is another possible contribution.

Of the uniform N32 error, 76.2% lies in the two 0.125-wide bands immediately *outside* the coefficient-transition/interfaces, just 25% of domain volume. The high error is spread across y/z in those bands, not uniformly across all x. The position of the coarse cells relative to the material transition is thus the first target. Refinement indicators based on the quantity of interest or local truncation/solution error are consistent with the broad AMR literature; see [Feng et al. 2018](https://doi.org/10.1016/j.jcp.2017.09.065) for the conservative composite-grid interface operator and [Pernice & Philip 2006](https://doi.org/10.1137/040609069) for radiation-diffusion AMR. This experiment uses the *measured* error map to choose a fixed geometry, and is not a production error estimator.

The saved initial `sigma_R` field compared with conservatively averaged uniform N128 has volume-weighted L1 `0.01349139` for center SMR and `0.01349290` for outer SMR (a 0.011% difference). Therefore the 65% Er improvement is not explained by a decrease in the *global* extinction-field sampling error. The placement may still change the local extinction error at the transition and its interaction with the discrete face operator.

## Controlled comparison

Root grid 32×56×56, periodic box [0,1]×[0,1.75]², 8³ MeshBlocks. Exactly half of the root blocks are refined by one level in both layouts. Center: `0.25≤x≤0.75`. Outer: `0≤x≤0.25` and `0.75≤x≤1`. Each has 882 blocks and 451,584 active cells, compared with 196/100,352 for uniform N32 and 1568/802,816 for uniform N64. Interfaces stay at x=0.25 and 0.75. The physical density/opacity slab **stays in the center** in both runs.

The 10x test uses Er=1+0.5 cos[2π(x+y/1.75+z/1.75)], variable LP limiter, radiation-only FLD, dt=2.5e-8, 12 steps to t=3e-7. The constant-opacity control uses the same physical Er and dt. The independent 100x test reuses the prior fixed-λ=1/3, Er amplitude 0.05, dt=2.5e-4, t=0.003 setup; absolute errors between the 10x and 100x tests must not be compared directly. Newton and FGMRES tolerances remain 1e-10. For all new and matched saved stencil runs, `post_schur_smooth=0` is an **experimental diagnostic setting**, not a proposed production default. The stencil variants are current and the previous opt-in quadratic-normal plus coarse-tangent `cellavg_pi`.

All values below are volume-weighted absolute Er L1 after conservative averaging of the matched uniform N128 numerical reference to each cell. The N128 solution is **not exact**.

| Problem | Uniform N32 | Center current | Outer current | Center cellavg Pi | Outer cellavg Pi | Uniform N64 |
|---|---:|---:|---:|---:|---:|---:|
| Constant opacity, variable limiter | 8.286864e-6 | 3.009573e-5 | 3.009168e-5 | 8.267640e-6 | 8.264309e-6 | 1.750592e-6 |
| Smooth 10x opacity, variable limiter | 3.725615e-5 | 4.234969e-5 | 1.748529e-5 | 3.682398e-5 | 1.286647e-5 | 7.815676e-6 |
| Smooth 100x opacity, fixed λ=1/3 | 4.063756e-6 | 6.700385e-6 | 2.014577e-6 | 6.664400e-6 | 1.987588e-6 | 8.997420e-7 |

At the same active cell count, moving the refined half to the outer quarters reduces L1 by **65.1%** for the best 10x stencil and **70.2%** for the best 100x stencil. The constant-opacity control changes by <0.05%. In the 10x case, the geometry change is larger than the 13.1% gain from changing the stencil at fixed center layout. The new outer-SMR solution is better than its same-coarse-width uniform N32 control but remains 1.65× (10x) or 2.21× (100x) above uniform N64; uniform N64 uses 1.78× as many active cells as this SMR layout.

For the 10x outer runs, both stencils completed 12 Newton solves without retry. Current/cellavg Pi used 48/36 FGMRES iterations, exactly their respective center-layout totals. In the 100x case, current used 36 in both placements; cellavg Pi used 24 center and 36 outer. All new runs were positive, converged, had maximum reported true relative FGMRES residual below 1e-10, and conserved total Er to ≤1.6e-14 relative. Shared-node wall times are retained in CSV but do not establish a performance ratio.

## Finer placement test at root N64

The root-N32 block width is 0.25, so a 50%-refined layout cannot cover narrow bands on *both* sides of each coefficient transition. A separate 4-node exclusive test reused the same physical 10x case, uniform N128 reference, fixed dt, final time and solver tolerances, with root 64×112×112, 8³ MeshBlocks, one refinement level. All layouts have 7056 blocks and 3,612,672 active cells: center [0.25,0.75], outer [0,0.25]∪[0.75,1], and transition bands [0.125,0.375]∪[0.625,0.875]. The first two have two coarse-fine x interfaces; the last has four.

| Layout | Current L1 | Cellavg Pi L1 | Cellavg Pi L∞ | Current FGMRES | Cellavg Pi FGMRES |
|---|---:|---:|---:|---:|---:|
| Center | 1.004134e-5 | 7.436595e-6 | 7.168759e-5 | 60 | 48 |
| Outer | 4.029760e-6 | **1.397116e-6** | **3.815256e-5** | 60 | 60 |
| Transition bands | 1.100248e-5 | 2.211226e-6 | 2.182593e-4 | 84 | 72 |

Uniform N64 L1 is 7.815676e-6, with 802,816 active cells; uniform N128 is the reference and has 6,422,528 cells. All six N64-SMR cases converged in 12 Newton solves, kept Er positive, showed no retry, and had true FGMRES relative residual <1e-10 and total Er drift <5.9e-15. The transition-band layout was **58.3% worse** in L1 than outer with the same cells and cellavg Pi, despite resolving the material transition on both sides. Its four new coarse-fine interfaces coincide with additional error peaks in the x profile, and it leaves the low-opacity regions near the periodic edges coarse. This is evidence against blindly refining both sides of a coefficient jump. It is not a proof that interface count alone causes the difference.

The root-N64 outer layout improves L1 by 5.59× over uniform N64 at 4.5× as many active cells, while using 56.25% of uniform N128's active cells. It is also 9.21× lower error than the root-N32 outer layout at 8× the active cells; the N128 reference limits formal convergence-order claims. FGMRES iterations rise from 48 (center cellavg Pi) to 60 (outer cellavg Pi), a 25% increase, but error falls by 5.32× at the same cell count. Single wall times on the exclusive 4-node job are recorded but do not establish statistically stable runtime ratios.

## Interpretation and limits

This is a strong counterexample to solving the variable-coefficient global error by interface interpolation alone. Error from the coarse cells immediately outside the material transition was dominant. Concentrating cells where the measured error is highest is more effective at the same cell count. The constant-opacity control isolates the important role of the coefficient distribution; it does not prove that only low extinction matters. Error changes at the material transition and coarse-fine interface may interact. The exact decomposition into bulk truncation, coefficient sampling, and interface flux needs a discrete residual/defect calculation or manufactured variable-coefficient solution.

The best placement is problem- and time-dependent. Before any production adoption, test an error indicator on a second geometry, several times, and a genuinely coupled FLD problem. Preserve the conservative common-face flux. The result does not justify changing the publication solver, default post-Schur setting, or adopted paper figure.

## Files and provenance

- Self-contained Japanese HTML: `results/error_focus_report_ja_20261212.html`.
- Reproducible analysis: `diagnose_error_budget_20261212.py`, `diagnose_coefficient_sampling_20261212.py`, `analyze_error_focus_20261212.py`, `analyze_error_focus_n64_20261212.py`.
- CSV: `results/error_focus_comparison_20261212.csv`, `results/error_focus_n64_comparison_20261212.csv`, `results/error_focus_n64_xprofile_20261212.csv`, `results/highR_varcoeff10_error_blocks_20261212.csv`, `results/error_focus_uniform32_xprofile_20261212.csv`, `results/error_focus_coefficient_sampling_20261212.csv`.
- PDF/PNG: `results/figure_error_focus_accuracy_20261212.*`, `figure_error_focus_spatial_20261212.*`, `figure_error_focus_coefficient_20261212.*`, `figure_error_focus_n64_20261212.*`, `figure_error_focus_n64_spatial_20261212.*`.
- Inputs and Slurm scripts: `inputs/error_focus_20261212/`, `xd_error_focus_*_20261212.sbatch`.
- XD jobs: 363078 (1-step pilot), 363080 (10x), 363086 (constant), 363090 (100x), 363107 (N64 pilot), 363108 (N64 six-condition main), all completed exit 0. All initial/final HDF, all MPI-rank logs, exact input, binary/input SHA, environment and times are saved in `/home/kosuke/simulation/wor216_error_focus_20261212/`. The original XD runs including XDMF sidecars remain under `/work/mizutaniks/wor216_feng_lambda_20261211/error_focus_n64_*_20261212/`.
