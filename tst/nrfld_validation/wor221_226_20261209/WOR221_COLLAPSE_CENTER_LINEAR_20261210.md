# Linear-axis central view of the first-Schur correction error

## Complete central slice (recommended figure)

The first linear-axis plot below used the archived **sparse** field records.
To fill its white sampling gaps, XD jobs 361660 (no PC), 361661 (FGMRES+MG),
and 361662 (independent strict reference) replayed only the same c22553→22554
physical step with a disposable diagnostic build. The modified first-Schur
source SHA-256 is
`d442f32da2aafd09792b824cb871f6ab4eba92a1281c225455378c0519dcd5b4`;
binary SHA-256 is
`5159bad273c22848959abdf840a9ec5532c10cb3b4d5785d320a85d3bcaba018`.
The input/checkpoint/table hashes and job statuses are in
`wor221_restart_analysis/collapse_run_manifest.csv`. No publication source,
default, or original checkpoint was changed.

`wor221_restart_analysis/collapse_midplane_relative_error_full_linear.pdf`
is the complete-slice replacement. Its x/z display limits are ±0.095 code
length, linear on both axes. The diagnostic records every active leaf cell
whose center lies in ±0.10 and whose y coordinate is the negative-side
central layer `-Δx≤y≤0`; the slightly smaller display box includes the
footprints of cells centered just beyond its edges. It includes every leaf
level intersecting the display, 15–21, rather than excluding the sparse
coarse cells. Most of the structure is at levels 17–21. The 1063²-pixel
rendering had **100% finite-cell coverage in all four panels**, with 11,716
distinct leaf cells per panel. The base radiation field was identical across
the three reruns (`maximum frozen base difference = 0`). The strict first
Schur solve reached native true relative residual `1.547e-15`.

The color and its common normalization are the same as the sparse version
below: `log10(|δE_k−δE_*|/23.8122393)`. The four panels remain no-PC k=1,
20, 88 and FGMRES+MG k=1. The compressed full-slice cell CSV and a
coverage/count receipt are next to the PDF/PNG. Regenerate with
`wor221_instrument_collapse_full_slice.py` (diagnostic source overlay) and
`wor221_plot_collapse_full_slice.py` (analysis). No-PC again solved its first
Schur system at k=88 but failed its second Schur solve; the displayed no-PC
fields are diagnostic iterates, not an accepted physical timestep.

## Initial sparse-data view

The figure `wor221_restart_analysis/collapse_midplane_relative_error_linear_center.pdf`
replots the previously archived signed correction error for the first frozen
Schur system at collapse checkpoint c22553. It uses the same four snapshots
as the wide symlog-axis map: no-PC FGMRES k=1, 20, 88 and FGMRES+MG k=1.
The axes are linear in x and z, each limited to ±0.10 code length. Only
AMR levels 17–21 (five finest levels) are drawn. The source was
`b669a8b3de8b77a8a6f9dc9b6bd4900d6a410eec`; the publication `src` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf` was not changed.

The plotted quantity is
`log10(|δE_k−δE_*|/E_{*,RMS})`, where `δE_*` is the independently strict
first-Schur correction and `E_{*,RMS}=23.8122393` code-energy units is its
sampled volume RMS. The denominator is shared by every pixel and panel;
this is **not** a cellwise ratio to a possibly zero reference value. The
color limits are the original wide-map absolute-error limits shifted by
the common normalization, enabling direct color comparison.

The midplane input is `wor221_restart_analysis/collapse_midplane_errors.csv`.
Its recorded slab is `|y_i|≤Δx_i`. Levels 20–21 were recorded in full;
coarser levels contain one saved cell per four indices in each direction,
so sparse points and white areas outside the finest blocks reflect sampling.
The figure is a map of **linear-iteration error within one physical step**,
not a sequence of collapse times. The no-PC k=88 field is a diagnostic
first-Schur iterate; that solver failed on its next Schur solve, so no
no-PC physical timestep was accepted.

Reproduce with `wor221_plot_collapse_center_linear.py`. The PDF, PNG,
filtered CSV, and parameter/count receipt are in `wor221_restart_analysis/`.
This initial view needed no new simulation. It is retained to show which
parts of the central slice were missing before the complete-slice rerun.
