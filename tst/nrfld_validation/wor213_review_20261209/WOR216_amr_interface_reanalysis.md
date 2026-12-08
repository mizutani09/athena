# WOR-216: coarse–fine interface error reanalysis

Status: existing WOR-206 data reanalyzed, then a new smooth fixed-interface
diffusion convergence study completed with the fixed production solver.
The new study measures spatial order and discrete common-face cancellation
for its own smooth fixed-limiter case; the earlier nonlinear thermal-wave
front comparison remains a separate single-resolution result.

## Source data and comparison

The complete static-interface test in
`/home/kosuke/simulation/wor206_amr_runs_20261205/static50_default`
has a root 32³ mesh, finest 64³, a fixed level-1 cube `[-50,50]³ cm`, and
an active coarse–fine face at x=50 cm. The paired uniform 64³ run is
`/home/kosuke/simulation/wor206_amr_runs_20261205/uniform64`. Both run to
elapsed time \(10^{-7}\) s on `[-100,100]³ cm` with the same physics and
3.125 cm finest spacing. Their input and binary provenance and original
metrics are documented in
`doc/wor206_amr_qualification_20261205/README.md` of the WOR-206 branch
(candidate commit `e5435c28a3fa566ef6f463c0be471a7ca7e30f6a`). These
runs predate the final fixed commit, and are reused evidence rather than
new final-code measurements.

`amr_interface_error.py` reads the saved HDF fields and projects the
uniform-grid **cell values as cell averages** onto each AMR leaf cell. A
coarse leaf receives the arithmetic mean of its eight corresponding fine
uniform cells; a fine leaf receives the single corresponding value. It does
not compare an interpolated point value to a cell average. The CSV records
every selected cell in |y|,|z|<25 cm and 37.5≤x≤62.5 cm; the PDF shows
signed error by level and position across x=50 cm.

## Findings

At \(10^{-7}\) s, the volume-weighted absolute Tgas error against the
uniform numerical solution is 0.117289 K over the full domain; its maximum
is 12.7343 K. Erad equivalents are \(9.41283\times10^{-7}\) and
\(2.31029\times10^{-4}\) erg cm⁻³. The original contrast-normalized L1
values are 0.00156565 (Tgas) and 0.00175787 (Erad). The front positions
are 58.08527 cm (AMR) and 57.82520 cm (uniform), a +0.26007 cm offset.
The PDF explicitly shows interface-near error; it is a comparison of two
numerical discretizations, not a continuum error or measured order.

The original per-step history gives a maximum total-energy drift
\(8.88\times10^{-16}\) for the AMR run, versus \(1.33\times10^{-15}\)
for uniform; mass drift is zero. This is evidence that the common-face
exchange conserves globally. The stored HDF contains cell state, not the
discrete common-face flux; a face-by-face flux equality cannot be inferred
from sampled cell gradients. A dedicated face-flux diagnostic is still
needed for that stronger statement. Existing data have one active-interface
resolution, so no spatial convergence rate is claimed.

For the paper Figure 5 pair on `[-200,200]³ cm`, the earlier WOR-206
report found AMR and uniform values identical after conservative cell
averaging, with energy drift below \(6\times10^{-15}\). Its continuous
similarity profile is an approximation to the finite-exchange problem;
the existing seven-point **cell-averaged** similarity reference predicts a
10 K front at 61.22007 cm versus 60.75429 cm for the numerical solution.
The matched inputs retain a Rosseland opacity floor of 0.01 cm⁻¹, so this
comparison does not isolate a floor-free continuum limit. The Figure 5
caption and Discussion should distinguish these references.

## Reproduction and paper use

The new small artifacts are `interface_cell_errors.csv`,
`interface_error.pdf`, and `amr_interface_metrics.json`. Raw HDF, histories,
inputs, build SHA and old report remain in the local WOR-206 archive; the
new script runs only on those saved outputs. The final production solver and
paper TeX were not changed.

Suggested Discussion text: *A matched static-refinement control places a
nonzero thermal gradient across a coarse–fine boundary. At the same finest
resolution, its 10 K front differs from a uniform-grid calculation by
0.26 cm, while the volume-integrated total energy is conserved to
\(9\times10^{-16}\). These measurements establish conservation and quantify
the local mesh effect; they do not establish a spatial convergence order.*

Caption for supplemental figure: *Signed AMR-minus-uniform cell-average
error near the fixed x=50 cm coarse–fine interface. Uniform fine cells were
conservatively averaged onto each AMR leaf cell before subtraction; points
show individual cells in the central transverse patch.*

Adoption: the earlier conservation and matched-grid comparison may support
the Discussion with explicit source provenance. The following new study
supplies smooth-interface spatial-order and direct discrete-flux tests.

## Fixed-code smooth-interface convergence study (2026-12-09)

The existing `nrfld_diff_amr_interface` PGen was built from review branch
commit `650eef8d85298945e9696b0c34dd5b67884a8c37`, whose base is the
fixed paper commit `54494e9ee31c8abf87e2a7b9429748516383dd5d` with
`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`. Differences
under `src/` before this build consist only of two unrelated verification
PGens and a read-only streaming diagnostic permission in `fld.cpp`; the
diffusion PGen and solver arithmetic are unchanged. The MPI O3 double /
double-HDF binary SHA-256 is
`1f4e018ac29c08ff9521bedcda4285ca1b53830961d5ad5d7e6e31d3875351bb`.
Full build command and every input/command/binary hash are in
`wor216_smooth_manifest.json` and the local run tree
`/home/kosuke/simulation/wor213_runs_20261209/amr_smooth_study_v2`.

The 3-D Cartesian periodic domain has x in [0,1], transverse lengths
`8/N`, cubic cells, cubic 8³ MeshBlocks, and a static refined slab
0.25≤x≤0.75 spanning the transverse domain. The radiation field is the
exact initial **cell average** of `E_r=1+0.05 cos(2πx)`. Density is uniform,
opacity is constant 4, limiter fixed at 1/3, radiation-only diffusion is
used, and c, units and all solver settings follow the saved input. The
gradient is nonzero at both fixed coarse–fine interfaces. The paired
uniform control uses `2N×16×16` cells with the same finest spacing as the
AMR run (`N×8×8` root, one refinement level). The common final time is
0.003 code units. The reference is the analytic cosine **cell average** on
every leaf, with continuum eigenvalue `μ=[c/(3κρ)](2π)²` and a product of
`(1+μ Δt_j)⁻¹` over the actual output timesteps. This matches the code's
backward-Euler time discretization and isolates spatial error. The final
fractional timestep is included from the measured output times. No
continuum point value was compared against a numerical cell average.

| Root N | Finest Nx | Steps | AMR L1 | uniform L1 | AMR interface-band L1 | AMR max face mismatch |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 64 | 3 | 7.08666e-7 | 1.87163e-7 | 1.10841e-6 | 1.53e-14 |
| 64 | 128 | 5 | 1.79597e-7 | 4.68578e-8 | 5.17842e-7 | 3.05e-14 |
| 128 | 256 | 10 | 4.51957e-8 | 1.17238e-8 | 2.11422e-7 | 4.55e-14 |

The volume-weighted global AMR L1 observed orders are 1.980 and 1.991;
the uniform controls give 1.998 and 1.999. The AMR error is roughly 3.8
times the uniform error at matched finest spacing. The interface-band
values average cells within ±`2/N` of the two planes; because that band
shrinks with N, they are local diagnostics, not a global order estimator.
Initial field error is zero to HDF precision. All recorded Newton solves
strictly converge, min radiation energy is 0.95037 or higher, the maximum
absolute volume-integral change is 2.08e-17, and the summed diffusion
ledger is at most 4.70e-20. The **actual post-commit face diagnostic** sums
opposite integrated discrete face terms at x=.25 and .75 separately for
each step; its worst relative mismatch is 4.55e-14. The diagnostic computes
the flux from the solver's committed coefficients and state; it is not a
gradient reconstruction from an HDF snapshot.

The first local N=16 pilot was excluded because its 8-cell root blocks
intersected the nominal refinement slab on both sides, making the entire
domain fine and eliminating coarse–fine interfaces. This geometry finding,
not an outlier filter, determined the N=32/64/128 matrix. The pilot remains
in `/home/kosuke/simulation/wor213_runs_20261209/amr_smooth_study_v1`.

Rebuild from the independent build worktree with:

```bash
python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx
make -j12
python3 /home/kosuke/simulation/athena_wor213_verification_20261209/tst/nrfld_validation/wor213_review_20261209/wor216_smooth_interface_study.py \
  --binary bin/athena --source-input inputs/radiation/athinput.nrfld_diff_amr_interface \
  --out /tmp/wor216_smooth_rebuilt
```

The study script saves every input, command, log and HDF in the run tree.
Small paper artifacts are `wor216_smooth_summary.csv`,
`wor216_interface_cells_n{32,64,128}.csv`,
`wor216_smooth_interface_convergence.pdf`, and
`wor216_smooth_manifest.json`. Suggested supplemental caption:
*Volume-weighted radiation-energy L1 error for a smooth periodic cosine
diffusion mode crossing fixed coarse–fine interfaces at x=0.25 and 0.75.
AMR and uniform runs share the same finest cell width; exact cell-averaged
backward-Euler continuum values are the reference. The AMR sequence is
nearly second order while the discrete common-face fluxes cancel to
roundoff.*

Paper adoption: the smooth fixed-limiter diffusion interface supports an
approximately second-order spatial claim **for this controlled mode** and
an explicit common-face conservation claim. The earlier nonlinear thermal
wave supports its measured conservation and matched-uniform error only;
its own spatial order and face-by-face flux values remain unmeasured.
