# Draft caption: FLD layout and inner-tolerance weak scaling

**Figure Sy.** Weak scaling of the table-free 64³-cell-per-rank NR-FLD
sample on XD2000/M-test-a. (a) Per-rank zone-cycle throughput and
(b) efficiency relative to the same inner tolerance on one 112-rank
node. The original periodic block grids are 7×4×4, 10×7×8,
10×14×8, and 20×14×8 at 1, 5, 10, and 20 nodes; the elongated grids
are 7×4×4, 7×4×20, 7×4×40, and 7×4×80. Both use one 64³
MeshBlock/rank, FMG/MGI 2+2, and the same executable. Only the
FGMRES inner tolerance (`1e-8` or `1e-5`) and integer periodic
tiling change. Points are medians of three 30-cycle runs with one
warmup cycle; whiskers span observed run minima and maxima, and
efficiency bounds propagate those ranges rather than representing
confidence intervals. The elongated/`1e-5` variant achieves
0.967093 s/step at 20 nodes and 80.78% 1-to-20 weak efficiency.
FGMRES iterations change with global layout (189 to 146 from
1 to 20 nodes for this variant), so the wall-time gain should not be
described as a pure communication improvement. The combined
20-node conserved-history and field gate remains pending.
