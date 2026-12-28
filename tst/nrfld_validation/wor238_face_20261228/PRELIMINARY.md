# WOR-238 frozen-field preliminary result (2026-12-28)

This is the frozen-stage snapshot. The later ghost-layer, evolved XD, and
resolution results are in `REPORT_ja.md`.

Base: `mizutani09/athena` commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`.
Worktree/branch: `athena_wor238_face_20261228`, `codex/wor238-face-closure-20261228`.
No production defaults, implicit diffusion/drift, paper, or `main` changed.

## Source audit

* `src/task_list/time_integrator.cpp:983-1085`: with the default implicit mixed-frame drift, `SRC_TERM` follows the explicit radiation integration and precedes `SEND_FLDADV`; `SETB_FLDADV`, physical BC, and any prolongation finish before the next stage's hydro flux. Explicit drift uses the older exchange-before-source ordering because its source reads radiation ghosts.
* `src/hydro/calculate_fluxes.cpp:43-44`: each hydro flux call updates opacity and constructs radiation face states before HLLC/HLLD. `src/fld/fld.cpp:98-120` computes default `sigma_r` from density over all ghost cells, rather than communicating `sigma_r` or closure coefficients.
* `src/bvals/cc/bvals_cc.cpp:327-342,528-550`: same-level cell-centered boundary exchange packs and sets `NGHOST` layers for face, edge and corner neighbors. The same operation works for local neighbors and MPI buffers; direct rank-pair equality has not yet been measured.
* `src/fld/calculate_radiation_face_states.cpp:62-207`: the center closure uses centered differences where neighbors exist and clamps to one-sided differences at the outer array edge. PLM needs two closure-state ghost layers, but a centered derivative of the outermost ghost then needs a third `E_rad` layer. PPM analogously needs four `E_rad` layers. The code overwrites only lambda and zeta (`ARAD`) at every MeshBlock end face with the arithmetic mean of adjacent cell-center values. `E_rad` retains reconstruction. This is unconditional; increasing `NGHOST` alone does not remove it.

## Frozen analytic 2D stencil comparison

`frozen_analytic.py` evaluates independent face truth for `E=exp[0.4 sin(2π(kx x+ky y)+0.31)]` and constant `sigma_R` chosen so max R is 10^-3, 1, 3, or 100. Initial cell values are 8x8 Gauss-Legendre averages. Cartesian `N=24,48,96,192` and four blocks per direction are used. A is current PLM interior plus block-end mean, B full mean, C full PLM with sufficient halo, D full face-gradient evaluation with both normal and tangential components, and `D_normal_only` drops tangential gradients. A/B/C use the exact uniform-grid van Leer scalar PLM formula from `src/reconstruct/plm_simple.cpp`. These are *offline stencils*, not Athena++ or MPI measurements. `frozen_plm.csv` has separate left/right, entire/inside/boundary, lambda/zeta, L1/Linf rows.

At N=96, x-face block-boundary lambda L1 (left side; D has a common value):

| field, max R | A | B | C | D | D normal only |
|---|---:|---:|---:|---:|---:|
| normal, 3 | 9.523e-5 | 9.523e-5 | 8.661e-5 | 3.025e-5 | 3.025e-5 |
| tangent, 3 | 6.593e-5 | 6.593e-5 | 6.593e-5 | 6.593e-5 | 7.727e-2 |
| oblique 3:4, 3 | 1.803e-3 | 1.803e-3 | 1.649e-3 | 1.175e-3 | 3.520e-2 |
| oblique 3:4, 100 | 7.046e-3 | 7.046e-3 | 7.069e-3 | 3.574e-4 | 1.497e-2 |

For oblique 3:4 and max R=3, N48->96 observed boundary lambda L1 order is A/B 2.11, C 1.82, D 1.97. At max R=100 it is A/B 1.43, C 1.17, D 2.34; the sharp closure variation warrants another resolution before asserting asymptotic order. The local tangential test gives lambda=5/24 and zeta=461/384 at R=3; a normal-only gradient gives lambda=1/3 and zeta=4/3. Thus a two-point *normal-only* direct evaluation is not suitable, even though its normal diffusive flux vanishes in this case.

At N192 for oblique 3:4/max R=100, boundary lambda L1 is A/B=0.00519, C=0.00513, D=0.0000865. N96->192 orders are only 0.44/0.46 for A/C versus 2.05 for D. The steep transition remains unresolved for A/C in this range, so no asymptotic order is assigned to them.

These data favor D for further trial, but do not establish a production choice. A retains a simple shared-face construction and its measured second-order smooth-field error can be competitive; C can have larger extrema in oblique cases and requires an extra ghost layer or owner-side coefficient exchange. Runtime/communication, PPM, rank-pair equality, AMR reflux, and evolved pulse results remain to be measured.

## Actual frozen first-stage MPI diagnostic

An isolated diagnostic binary (double precision HDF5, MPI, `-nrmgfld`, HLLC-FLD) ran the same analytic cell averages at `16^3`, k=(3,4,0), max R=3. One block on one rank and eight cubic blocks on two/eight ranks were compared. PLM uses `NGHOST=3`, PPM uses `NGHOST=4`, so C has one extra Er ghost layer; all five methods share the same binary per order. Every run completed one cycle with variable limiter and the radiation force, mixed-frame terms/transport, and Riemann radiation pressure enabled. The first reconstructed faces were dumped before any update. The `16^3` test resolves the 3:4 wave poorly and serves primarily to test shared-face consistency and partition sensitivity.

For both PLM and PPM, A/B/C/D/normal-only yielded bitwise-identical emitted `Er`, lambda, and zeta on both representations of all 1536 shared physical faces, including cross-rank pairs in all three directions (`actual_frozen_summary.csv`, `actual_frozen_ppm_summary.csv`). A has a split-versus-one maximum lambda difference of 0.0348818 on x and 0.0367133 on y; B/C/D have zero at output precision. This is a partition dependence of the *method* on the face, separate from shared-face mismatch. At `16^3`, PPM x-boundary lambda L1 is A/B=0.041130, C=0.055316, D=0.037837, normal-only=0.050206.

`shared_flux_summary.csv` compares initial Godunov fluxes **before** any flux correction in the PPM build. Every method has zero shared-face mismatch at the 17-digit CSV precision for mass, all three momentum components, gas total energy, and radiation transport, including 1536 cross-rank pairs. A's maximum split-versus-one differences are 0.0060492 mass, 0.0084743 momentum, 0.0160967 gas energy and 0.0021945 radiation transport in code units; B/C/D give zero. These data do not yet measure the post-correction update or AMR reflux.

Actual-run reproduction: `WOR238_XORDER=3 bash tst/nrfld_validation/wor238_face_20261228/run_frozen_actual.sh <absolute-output-directory>` after configuring `--nghost=4`; use `WOR238_XORDER=2` and `--nghost=3` for PLM. Then run `analyze_actual_frozen.py` and `analyze_shared_flux.py`. Raw logs and face CSV are retained locally under `actual_frozen_*_runs/` and are ignored by Git; result summary CSV is versioned.

## Small evolved pulses

The same double-precision local binary advanced a smooth Gaussian pulse on `32x16x16` cubic cells to `t=0.0004` code units with PPM, variable limiter, and physical radiation force/work active. Two partitions (cubic blocks of 16 or 8) and A/B/C/D were run at the same final time. The x-aligned test is summarized in `evolved_metrics.csv` and `evolved_comparison.csv`; the oblique (normalized k=(1,1), physical gradient ratio 1:2) pulse has full 3-D HDF5 integration in `oblique_metrics.csv` and `oblique_comparison.csv`, with final map `oblique_final.png`. A second oblique run ends at `t=0.0001`, before the limiter relaxes almost to 1/3; see `oblique_short_results/`.

All local runs remain positive and conserve global mass and gas+kinetic+radiation energy within `4e-16` by double HDF integration. Five accepted cycles reached `t=0.0004`; the initial `dt_zero_initialization` event is expected and not a Newton failure. At `t=0.0001`, oblique lambda_min=0.31473 (initial 0.21469), and A's block16-vs-block8 rho L1 is 0.00311 of the rho spatial span. B/C/D have zero partition difference in the reported fields at double-output precision. A-vs-D differences are small in absolute physical units; this short pulse does not establish an absolute-accuracy winner. The high-resolution XD comparison and thick/thin case are handled separately.

Run: `python3 tst/nrfld_validation/wor238_face_20261228/frozen_analytic.py --output tst/nrfld_validation/wor238_face_20261228/frozen_plm.csv`.
