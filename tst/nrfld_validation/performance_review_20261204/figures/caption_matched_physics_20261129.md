# Matched-layout sample weak-scaling figure caption (draft)

**Figure X.** Weak scaling of the table-free, periodic 3-D sample on
XD2000/M-test-a with one 64³-cell MeshBlock and MPI rank per core
(112 ranks/node). HD, MHD, and grey NR-FLD each use elongated
7×4×(4,20,40,80) block grids at 1, 5, 10, and 20 nodes. Panel (a)
shows million zone-cycles per second per rank; panel (b) shows
one-node-normalized efficiency, T(1 node)/T(N nodes). Points are
medians of three independent 30-cycle runs after discarding the first
cycle. Whiskers indicate observed minima and maxima, or their
propagation to efficiency, rather than confidence intervals. The FLD
build uses the opt-in hydro/diffusion closure, FMG with FGMRES fallback,
FGMRES inner tolerance 1e-5, and fixed 2+2 multigrid smoothing.
At 20 nodes, weak efficiency is 94.14% for HD, 96.51% for MHD, and
80.78% for NR-FLD. Median FLD step time is 13.38 times HD and
5.37 times MHD on this sample. The dashed line indicates the 90%
weak-efficiency target. HD/MHD and FLD were measured in separate jobs
with their respective physics builds on the same queue and layout.

This figure is a sample weak-scaling comparison within Athena++.
The FLD candidate passed a 20-node conserved-history check, with
relative mass drift 2.91e-12 and combined gas-plus-radiation energy
drift 3.13e-10 over 30 cycles. At the same elongated 20-node layout,
relaxing the FGMRES inner tolerance from 1e-8 to 1e-5 changed the
saved primitive and radiation fields by at most 1.14e-12 relative to
each field's maximum and preserved the nonlinear true-residual gate.
Short 3-D collapse and convection field pilots also passed, but
three-repeat five-node timing did not show a speed gain from the
relaxed tolerance. Continuous execution and checkpoint restart of the
selected sample agree at 1 and 20 nodes to at most 2.31e-14 relative
to the saved field maximum. Bytewise source replays of all three
physics builds were rebuilt on XD2000; their 112-rank three-cycle saved
fields match the measured binaries exactly, including MHD magnetic
fields. Three-repeat one- and 20-node FLD replay timings overlap the
measured binary's ranges. Mapping the replays to reviewed publication
commits remains open before production adoption.
The Athena++ paper's 8–250-node Cray XC50 benchmark uses a different
machine and reference, so its published efficiencies are context only.
