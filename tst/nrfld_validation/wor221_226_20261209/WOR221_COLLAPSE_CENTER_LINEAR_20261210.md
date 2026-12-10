# Linear-axis central view of the first-Schur correction error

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
No new simulation or production-source change was needed.
