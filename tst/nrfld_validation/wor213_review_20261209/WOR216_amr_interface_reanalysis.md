# WOR-216: coarse–fine interface error reanalysis

Status: existing WOR-206 data reanalyzed; spatial convergence order and a
direct numeric face-flux ledger remain unmeasured. Do not claim either.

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

Adoption: the conservation and matched-grid comparison may support the
Discussion with explicit source provenance. A quantitative spatial-order
claim requires a new multiresolution smooth-interface study using the fixed
final code; a direct face-flux claim requires a flux diagnostic.
