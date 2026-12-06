# Proposed paper wording (no TeX edits)

## Section 4: performance

We measured the final double-precision implementation on XD2000 using
112 MPI ranks per active node and 64³ cells per rank. The periodic
three-dimensional test repeats the same local physical state as the
domain grows, with fixed cell width, timestep, and Newton–FGMRES+MG
convergence targets. We excluded initialization, one warm-up step, and
field output from each 30-step timing window. At 20 nodes (2240 ranks),
the median throughputs from three independent runs were 3.651, 1.474,
and 0.201 million zone updates s⁻¹ rank⁻¹ for HD, MHD, and MHD+FLD,
respectively. Relative to one active node, the weak-scaling efficiencies
were 94.3%, 94.9%, and 90.8%. The observed efficiency range for
MHD+FLD at 20 nodes was 87.1–98.1%, including variation in the
one-node reference. These are wall-time efficiencies: measured FGMRES
iterations fell from 300 to 271 over 30 steps between one and twenty
nodes, so the percentages also reflect changing solver work. Every
measured radiation step converged with one
Newton iteration; the true FGMRES residual remained below 10⁻⁸, and
no backup mechanism was invoked.

For the matched material-EOS test, we used identical initial gas and
magnetic states, grid, timestep, EOS, hardware allocation, MPI binding,
and compiler settings for MHD and MHD+FLD. Radiation energy and the
opacity table were included only in the latter. The median MHD+FLD/MHD
step-time ratios were 2.77 at one rank and 2.71 at eight ranks, with
the implicit radiation solve accounting for 32.1% and 38.6% of the
MHD+FLD wall time. A separate matched ideal-gas control gave ratios
of 4.95 and 5.74, respectively. These ratios describe the specified
fixed-grid, fixed-timestep tests; they should not be extrapolated to
different EOS or radiation regimes.

An additional nonmagnetic HD+FLD control, using the same fixed source,
periodic weak-scaling problem and native Newton–FGMRES+MG targets of
10⁻⁸, achieved 0.247 million zone updates s⁻¹ rank⁻¹ and 91.6%
weak-scaling efficiency at 20 nodes. All twelve runs at 1, 5, 10
and 20 nodes satisfied the convergence criteria. This supplementary
control confirms that the nonmagnetic FLD path also retains good
scaling under the final strict solver configuration; it is not part
of the three-series Figure 11.

## Figure 11 caption

Weak scaling on XD2000 for HD, MHD, and MHD+FLD with 112 MPI ranks per
active node and 64³ cells per rank. (a) Zone updates per second per MPI
rank. (b) Efficiency relative to one active node. Points are medians
of three independent 30-step runs; error bars span the observed range
(including the one-node reference range for efficiency). The domain
is enlarged by repeating a periodic unit cell while cell width,
local initial state, fixed timestep (10⁻⁴), and strict solver tolerances
remain fixed. Timing excludes initialization, one warm-up step, and
field output. The native Newton–FGMRES+MG solver was used without the
experimental FMG predictor. The FLD FGMRES count changes with node
count; this is a measured wall-time efficiency rather than a fixed-work
communication efficiency.

## Table 1 caption

Matched fixed-grid MHD and MHD+FLD cost on XD2000 using the same
material EOS, initial gas and magnetic state, 64³ cells per MPI rank,
fixed timestep (10⁻⁵), CPU binding and build options. Values are
medians of three independent 15-step runs, with initialization,
one warm-up step and field output excluded. Peak RSS is the maximum
among ranks and repeats. The radiation variant additionally includes
the opacity table and radiation field; its solver time share is shown
separately.

## Abstract and Summary candidates

- At 2240 MPI ranks, the final MHD+FLD code achieved 0.201 million
  zone updates s⁻¹ rank⁻¹ and 90.8% weak-scaling efficiency relative
  to 112 ranks (three-run median).
- In a matched material-EOS test, adding FLD increased the time per
  step by factors of 2.77 at one rank and 2.71 at eight ranks; the
  corresponding ideal-gas control gave 4.95 and 5.74.

Use the scope and observed ranges in Section 4 when quoting these
numbers. The material-EOS and ideal-gas ratios are distinct workload
results.
