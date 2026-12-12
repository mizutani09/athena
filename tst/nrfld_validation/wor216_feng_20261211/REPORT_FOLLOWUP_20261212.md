# WOR-216: literature and nonlinear FLD interface follow-up (2026-12-12)

**Status:** experimental result, not a production-solver recommendation. The combined variable-limiter/variable-opacity numerical reference is complete (XD jobs 362878 and 362879). The six SMR runs (362874) and the matched post-Schur-smoother ablation (362988) are complete. Publication source `54494e9e` and manuscript are unchanged.

## Source and methods

Isolated branch `codex/wor216-interface-literature-diagnostics-20261212`, initial experiment commit `4f45ccfd834e88465ab25fb0c562023504a4f56e`, `src` tree `4b44050a8fb2ff951770d36901b95a92c82e7b55`. XD binary SHA-256 `1f11ea19ff3fb8d913c64d981a184dd8b241ed9f7e9236ac0995c5ff6ce761c0`. The only solver addition is an **off-by-default** cell-average cubic normal ghost fill (`ATHENA_WOR216_CUBIC_NORMAL=1`), including the matching common face flux and matrix-free Jacobian action. It uses two coarse and two fine normal layers:

`G = (7/10) C0_t - (1/20) C1_t + (19/40) F0 - (1/8) F1`.

`C0_t,C1_t` are coarse cell averages shifted to the fine subface in the tangent directions. The coefficients reproduce normal cubic cell averages at the fine ghost location. Existing default switches remain off. The cubic proposal is **our derivation**, not a formula claimed to appear in Feng et al.

Main high-R case: radiation only; variable Levermore–Pomraning limiter; `Er=1+0.5 cos[2π(x+y/1.75+z/1.75)]`; periodic box `(1,1.75,1.75)`; fixed x-normal SMR slab `0.25≤x≤0.75`; root N32/finest N64, uniform N32/N64/N128 controls; 12 fixed steps of `2.5e-8` to `t=3e-7`; Newton/FGMRES tolerances `1e-10`; 32 MPI ranks. Input SHA-256 `b8efe35c...` for the original constant-opacity ablation. The N128 uniform solution is a **finite-resolution numerical reference**, not an exact solution; the N64/N128 Richardson estimate is reported separately. All comparisons average reference cells into each target cell.

## Literature scope

An OpenAlex `cites:` query returned **33 indexed citing works** on 2026-12-12 (`feng_citing_works_openalex_20261212.csv`). Title screening is documented in the CSV and is not a full-text review of every paper. Most are phase-field or multigrid papers without an immediately usable coarse/fine physical face-flux stencil. Relevant paths are:

- Feng et al. (2018), DOI `10.1016/j.jcp.2017.09.065`: LIF/QIF ghost interpolation, zombie variable and flux balancing. Their FAS force correction is a separate multigrid operation; applying it on top of our shared physical face flux would double count the correction.
- Tomida & Stone (2023), DOI `10.3847/1538-4365/acc2c0`: Athena++ AMR self-gravity multigrid uses related interface ideas, but the gravity MG boundary treatment is distinct from the NR-FLD composite physical operator.
- Wu et al. (2021), DOI `10.1016/j.jcp.2021.110794`: discontinuous, anisotropic coefficient finite-volume/MG approach. This motivates coefficient-aware tests, not a directly transplantable NR-FLD ghost stencil.
- Zhang (2011), DOI `10.1016/j.cma.2011.07.009`: conservative multidimensional coarse-cell polynomial reconstruction for fine ghost averages. A coarse-only quadratic tensor candidate was tested in the **independent local oracle**; it has not been integrated into Athena++.
- Pletzer et al. (2014), DOI `10.1016/j.jcp.2013.12.020`: compact cell-centered interface discretizations using quadratic ghost values or adjusted volumes. Adjusted volume changes the finite-volume mass term and is not an isolated interpolation switch in this backward-Euler solver.
- Chang & Yuan (2009), DOI `10.1016/j.cma.2009.01.023`: flexible finite-volume stencils for nonconforming diffusion meshes; promising for variable coefficient treatment, but requires a fresh conservative operator/Jacobian derivation.

No claim is made that every citing paper was implemented. Prior WOR-216 results already compared current LIF Δ, little-Π, point QIF Π/Λ, and a cell-average Π variant in Athena++; the present work adds cubic and local coarse-only/direct-face candidates without rerunning identical cases.

## Causal ablation in actual Athena++

Same-binary constant-opacity high-R runs, global volume-weighted `Er` L1 against uniform N128:

| Method | L1 | Interface-band share of total L1 | FGMRES iterations | Newton iterations |
|---|---:|---:|---:|---:|
| Uniform N32 (same coarse spacing) | 8.28686e-6 | — | — | — |
| Current | 3.00957e-5 | 87.44% | 64 | 12 |
| Fine four-sibling tangent average, old normal | 3.01329e-5 | 87.45% | 60 | 12 |
| Cell-average quadratic normal, old fine tangent | 1.21233e-5 | 68.95% | 205 | 36 |
| Quadratic normal + coarse tangent (`cellavg_pi`) | 8.26764e-6 | 54.47% | 173 | 36 |
| Cubic 2C+2F normal + coarse tangent | **7.56956e-6** | 50.27% | 168 | 36 |
| Uniform N64 (same fine spacing) | 1.75059e-6 | — | — | — |

The decisive error here is the **normal interface gradient**: tangent-only averaging changes L1 by +0.12%, while quadratic normal reconstruction lowers it by ~60%; coarse tangent then helps further. Cubic lowers global L1 another 8.4% versus quadratic and ~8.7% below same-coarse-width uniform N32 against the *same N128 reference*. Its Richardson-estimate L1 is `8.08552e-6` versus coarse uniform `8.8280e-6`, so ordering is consistent across these two references. This is one smooth mode, one resolution, and a numerical reference: it does not establish general superiority. Cubic uses more halo values and Newton iterations than current.

The initial-state independent local face oracle uses exact cell averages and 4×4 Gaussian integration of the continuum LP-FLD flux. At root N32, mean absolute local face-flux error (code-light units) is: current `1.44517e-2`, point QIF Π `3.89565e-3`, cell-average Π `9.62378e-4`, Zhang-style coarse-only quadratic `2.09193e-3`, cubic ghost `2.77610e-4`, and direct cubic face derivative `1.99126e-4`. The last two candidates except cubic ghost are **oracle only**. The oracle's coefficient sensitivity uses an optimistic centered-cell coefficient from exact ghost averages, **not the lagged face coefficient used by the actual solver**. Therefore it isolates a plausible gradient error but cannot quantify actual coefficient error on its own.

## Variable coefficient and nonlinear closure limits

On the existing smooth 10× opacity-contrast test with **fixed** limiter λ=1/3, current→cubic global L1 is `6.97207e-6 → 6.70589e-6` (3.82% lower); uniform N32 is `4.00363e-6`. On 100× contrast, `6.70038e-6 → 6.67072e-6` (0.44% lower); uniform N32 is `4.06376e-6`. At 100×, the unrefined half of the domain dominates the error, so a better interface stencil alone cannot cure that case. A separately tested point QIF Λ performs slightly better than cubic in these two cases (`6.63079e-6` and `6.65829e-6` respectively). The combined high-R variable-limiter + 10× variable-opacity case is now compared with uniform controls below. Do not attribute the preceding fixed-limiter results to full nonlinear FLD.

The N32 box-shaped refined patch corner/edge one-step pilot (Slurm 362871) completed for current and cubic: 322 blocks, `t=2.5e-8`, positive Er (`min≈0.5008`), total Er drift `5.8e-16`, Newton converged, true FGMRES relative residual ≤`9.84e-11`, no tangential retry. Cubic needed 3 Newton/16 FGMRES iterations versus current 1/7.

The **12-step box follow-up** (Slurm 362880) also completed for both modes, using the *same physical Fourier problem* and existing uniform N64/N128 controls as the slab study. Global Er L1 vs uniform N128: current `1.44157628e-5`, cubic `8.47463051e-6` (41.2% lower). Uniform N32 at the same coarse spacing is `8.28686408e-6`, so cubic **does not quite beat coarse uniform** in the box (2.3% higher), while uniform N64 is `1.75059161e-6`. Both modes converged all 12 steps with Er>0, no retries, true FGMRES relative residual <`9.84e-11`; Newton/FGMRES totals were current `12/76`, cubic `36/189`. Total Er drift was <`1.6e-15`. The actual solver-recorded, **integrated common block-face fluxes** pair across 504 coarse/fine block faces per mode over all 12 cycles, including x/y/z normals: maximum relative mismatch `1.97e-14` current, `4.90e-14` cubic. This verifies area-integrated coarse/fine cancellation on this aligned box patch, but does not prove every individual fine subface or dynamic regrid behavior. The `interface_band` and `refined_region` columns generated by the generic slab analyzer are x-slab diagnostics and must **not** be used to interpret the box case; only its global L1/L2/L∞ and initial-match columns are valid here.

The **combined high-R variable-limiter + smooth 10× opacity** SMR run (362874) completed all 12 steps for six modes; uniform N32/N64 controls (362878) also completed. All eight checked runs converged with positive Er, no retry, true FGMRES relative residual ≤`7.69e-11`. The six SMR FGMRES totals were current/little-Π/QIF Π/QIF Λ/cell-average Π/cubic = `48/36/72/96/72/84`; Newton totals = `12/12/24/24/24/24`. The one little-Π total-Er drift was `4.23e-13`, while the others were ≤`4.50e-15`; this is preserved rather than silently discarded. The uniform N128 reference completed (362879). Accuracy and health data are in `athena_highR_varcoeff10_20261212.csv` and `athena_highR_varcoeff10_sanity_20261212.csv`.

In the flat slab, cubic finite-difference Jv versus matrix-free Jv has coarse/fine-region relative L2 mismatch `6.76e-13` at perturbation `1e-4`; all 12 steps converged, saved Er>0, shared face flux mismatch ≲`4e-15` in the existing ledger normalization, no retry. The full logs and HDF are under `/home/kosuke/simulation/wor216_highR_cubic_20261212`.

## Decisions and limitations

1. **Keep the publication solver unchanged.** The normal-gradient reconstruction is a real and actionable target in the tested smooth high-R slab. Cubic improves that case modestly beyond quadratic, but its wider stencil and more Newton iterations need strong coefficient jumps, matter coupling, regrid, sharp-profile positivity, and performance assessment. The aligned box corner/edge multi-step test passed but does not cover general AMR geometry.
2. **Do not promise SMR beats uniform at equal fine spacing.** It does not in these cases. A single local stencil cannot remove error in the coarse half of the domain.
3. **Do not infer a 100× or nonlinear variable-opacity cure from the high-R constant-opacity result.** The error budget changes with coefficient field and grid coverage.
4. **The actual lagged face coefficient remains to be logged** in a matched solver diagnostic before making a quantitative gradient-versus-coefficient decomposition of the full nonlinear residual. The combined variable-opacity experiment is complete; results follow below.

## Reproduction and storage

Regeneration scripts: `analyze_highR_followup_20261212.py`, `analyze_highR_cubic_20261212.py`, `analyze_cubic_varcoeff_20261212.py`, `highR_face_oracle_20261212.py`, `plot_highR_followup_20261212.py`, `audit_cubic_runs_20261212.py`, `audit_highR_box_pilot_20261212.py`, `analyze_highR_box_main_20261212.py`, `audit_box_face_pairing_20261212.py`, `analyze_highR_varcoeff10_20261212.py`. All use saved HDF/logs, not a refitted input. Slurm batch scripts and opt-in inputs are in this directory. Existing raw data are under `/home/kosuke/simulation/wor216_highR_followup_20261212`, `/home/kosuke/simulation/wor216_highR_cubic_20261212`, `/home/kosuke/simulation/wor216_cubic_varcoeff_20261212`, `/home/kosuke/simulation/wor216_highR_box_20261212`, `/home/kosuke/simulation/wor216_highR_box_main_20261212`; combined raw data under `/home/kosuke/simulation/wor216_highR_varcoeff10_20261212`. Slurm: 362853, 362861/362862/362865, 362867, 362870/362874, 362871/362880, and 362878/362879, 362985/362986/362988 (all completed). Superseded pending job 362873 was cancelled before execution and replaced by 362878/362879 to use a one-node short queue for N32/N64.

## Completed combined nonlinear-closure / variable-opacity result

The 12-step high-R case with **variable LP flux limiter and smooth 10× opacity variation** used the same 32-rank slab geometry and tolerances. Initial cell averages agree with uniform N128 to about 2e-15. Against the uniform N128 numerical reference, global Er L1 is: uniform N32 `3.725615e-5`, uniform N64 `7.815676e-6`, current SMR `4.234969e-5`, little-Π `4.170427e-5`, QIF Π `3.785256e-5`, QIF Λ `3.744129e-5`, cell-average Π `3.682398e-5`, cubic `3.742217e-5`. Cell-average Π is best: **13.05% lower L1 than current**, and just 1.16% lower than same-coarse-width uniform N32. Cubic is 11.64% lower than current but 0.45% *higher* than uniform N32. Richardson-estimate ordering is similar. This is a modest gain, **not a dramatic nonlinear-FLD cure**. In the best cell-average Π run, the unrefined region has mean absolute error `7.06191e-5` versus `3.02887e-6` in the refined region; global error is limited by coarse-region and coefficient/closure effects, not only ghost interpolation. All 12 steps converged, min Er>0, true FGMRES relative residual <=7.69e-11, no retries. Little-Π total-Er drift `4.23e-13` is retained in the record; other drifts <=4.50e-15.

## Why the FGMRES total grows

A single FGMRES solve did **not** become harder. In the constant-opacity high-R slab, current has 12 Newton solves/64 total FGMRES iterations (5.33 per solve); cell-average Π has 36/173 (4.81 per solve); cubic has 36/168 (4.67 per solve). For the combined 10× case, current has 12/48 (4 per solve), cell-average Π 24/72 (3 per solve), cubic 24/84 (3.5 per solve). The increased total is the number of extra Newton solves.

The default multilevel `post_schur_smooth=16` is read in `src/linear_solver/schur_linear_solver_driver.cpp`; `src/linear_solver/schur_correction_smoother.cpp` then smooths the **computed correction after FGMRES**. The high-order physical face correction is synchronized in `NRFLD::SyncCorrectionFaceMoments` during the matrix-free Schur action, whereas the post smoother uses its own seven-point stencil. This makes a discrete-operator inconsistency a plausible mechanism, but the matched ablation, rather than source inspection alone, is the key evidence. The one-step trace with default16 yields first Newton-trial L2 residual `8.51e-8` (cell-average Π) or `4.71e-8` (cubic), then two extra corrections; with post0, first-trial L2 is `1.78e-16` or `3.01e-14`, so one Newton solve suffices.

Full 12-step **same binary and physical input**, changing only `post_schur_smooth=16→0`, confirms the mechanism. Constant-opacity cell-average Π: Newton/FGMRES `36/173→12/53`; cubic `36/168→12/48`. Combined 10× opacity: cell-average Π `24/72→12/36`; cubic `24/84→12/36`. Current remains `12/64` and `12/48`. The final Er field changes by at most `1.61e-12` (constant opacity) or `6.57e-12` (10× opacity), and global L1 is unchanged to displayed precision. All 12 steps still converge, without relaxed tolerances. Detailed rows are in `highR_no_post_smooth_full_20261212.csv`; raw logs/HDF under `/home/kosuke/simulation/wor216_highR_no_post_full_20261212`; Slurm 362985/362986/362988. **This is an experimental diagnostic, not permission to change production defaults.**

## Wider literature and prioritized alternatives

1. Pernice & Philip (2006), DOI 10.1137/040609069, treat implicit *radiation diffusion* on AMR. Their coarse-side tangent alignment can feed either a normal fine ghost or a **direct fine-face flux**; coarse integrated flux is the sum of fine fluxes. They report similar performance for quadratic and adjusted linear interpolation, and note material-coefficient jumps. A direct conservative fine-subface flux built from cell-average polynomials is the most relevant **untested** alternative to the present ghost route. It requires a matched residual/Jv and shared coarse flux; the local oracle's direct cubic face derivative was better than the cubic ghost but has not run in Athena++.
2. Philip et al. (2013), arXiv:1302.6303, show 3D nonequilibrium radiation diffusion with AMR, distinguish face/edge/corner ghost cases, and report linear interpolation sufficient for second-order accuracy in their tests. They caution that higher-order interpolation can overshoot to negative energy/temperature. This argues for positivity testing on fronts and regrid before any high-order adoption.
3. Zhang (2011), DOI 10.1016/j.cma.2011.07.009, offers conservative coarse-cell polynomial reconstruction. Our local coarse-only quadratic oracle is *worse* than the integrated cell-average Π in the smooth high-R face test; it is not a leading replacement without further coefficient-aware treatment.
4. Pletzer et al. (2014), DOI 10.1016/j.jcp.2013.12.020, discuss compact quadratic-ghost and adjusted-volume schemes. The latter changes the physical control volumes and BE mass term and is not an interpolation-only switch.
5. Chang & Yuan (2009), DOI 10.1016/j.cma.2009.01.023, motivate coefficient-aware nonconforming finite-volume stencils. This is promising for the 10×/100× opacity cases, but is an operator redesign, not a ghost-weight tweak. A small assembled variable-coefficient oracle should come before code integration.
6. For sharp radiation fronts, monotone/bounded conservative interpolation and local low-order flux fallback deserve study; high-order negative weights can violate positivity. Any such fallback makes the face flux nonlinear and needs consistent Newton/Jv treatment.

A multilevel FAC/Galerkin preconditioner may reduce linear iterations in other cases, but **the current evidence does not identify per-solve FGMRES convergence as the bottleneck**. First correct or bypass the post-solve smoothing mismatch in an isolated experiment and verify nonlinear closure, matter coupling, sharp fronts, dynamic regrid, and performance. Publication source/default remains unchanged.
