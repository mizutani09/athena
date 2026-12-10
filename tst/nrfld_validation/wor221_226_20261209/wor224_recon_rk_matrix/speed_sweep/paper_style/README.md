# WOR-224 pulse speed sweep: manuscript typography

`wor224_speed_sweep_paper_style.pdf` retains the original 2×2 panel
arrangement, plotted quantities, axes, colour/order assignments, and
solid-RK2/dashed-RK3 line convention. Only typography and marks were
changed: DejaVu Sans, embedded type-42 PDF fonts, 19 pt axis labels,
16 pt ticks, 15 pt legend, 2 pt lines, 7 pt markers, and 1.2 pt spines.
These match the established paper Figure 10/Figure 11 style. The plot
comes solely from `../results/wor224_speed_sweep_metrics.csv`; no run
or metric was changed. Regenerate with `python3 replot_paper_style.py`
from this directory's parent. `manifest.json` records input, script,
and output SHA-256 values.

The explicit SSPRK2/3 choice affects the explicit transport stage.
`src/main.cpp` performs one common full-step implicit FLD solve **after**
the RK stages. In the completed sweep, the imposed travel rises from
6.001 to 48.006 cells, but the measured mean advection Courant number
is only about 0.000816–0.00549 because the physical end time spans
roughly 7,350–8,755 small steps. RK2–RK3 moving-profile differences in
Tgas contrast L1 are only 1.0e-5–4.5e-5, whereas the static/moving
frame discrepancy is typically 2.5e-4–1.6e-3. Thus the observed
frame discrepancy is not primarily sensitive to explicit RK order in
this protocol. Spatial reconstruction, frame alignment/interpolation,
and the common implicit update remain possible contributors; this
experiment does not quantify their individual shares. More travelled
cells at the same small Courant number do not isolate a time-order
effect. A controlled timestep-refinement experiment would be needed
to measure the RK-specific temporal order.
