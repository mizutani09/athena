# Paper-ready wording from the final-source measurements

**Status:** The 20-node measurement is queued. Update the weak-scaling
sentence, Figure 11 caption and Abstract/Summary values after it passes
validation. The table-EOS cost experiment is complete.

## Section 4 draft

We measured weak scaling of the final HD, MHD, and MHD+FLD executables on
XD2000 using 112 MPI ranks per active node and one 64³-cell MeshBlock per
rank. The periodic initial state was repeated over the enlarged domain, so
the local cell size, fluid and radiation state, and fixed time step of
`10^{-4}` were unchanged. All runs used double precision, the release
compiler flags, and, for FLD, the native Newton–FGMRES solver with a
multigrid V-cycle preconditioner and strict `10^{-8}` nonlinear and true
linear convergence targets. Each point is the median of three independent
30-step windows following one warm-up step; error bars show the observed
range. Relative to one active node, the five-node weak-scaling efficiencies
were 95.3% for HD, 97.0% for MHD, and 96.6% for MHD+FLD. At five nodes the
respective throughputs were 3.716, 1.480, and 0.0813 million zone updates
per second per rank. Every timed FLD step converged in one Newton iteration
and ten FGMRES iterations, with the maximum measured true linear residual
below `10^{-8}`. The implicit FLD solve accounted for 84.3% of the FLD
run time at five nodes. At ten nodes, the efficiencies were 95.0%, 96.1%
and 92.5% for HD, MHD and MHD+FLD, respectively, with throughputs of
3.706, 1.467 and 0.07785 million zone updates per second per rank. All
measured FLD steps converged; the ten-node runs used 286 FGMRES iterations
over 30 measured steps and no backup events.

A matched material-EOS and opacity-table benchmark used the historical
WOR-201 problem generator with the final solver source in isolated build
copies. At one and eight MPI ranks, median MHD and MHD+FLD wall times were
0.437 versus 2.526 s per step and 0.515 versus 2.728 s per step, giving
cost ratios of 5.78 and 5.30, respectively. Peak resident sets per rank
were 296 versus 705 MiB and 368 versus 775 MiB. The implicit FLD solve
occupied 67.4% and 68.4% of the FLD wall time. Both variants used the same
material EOS, initial fluid and magnetic fields, fixed time step, MPI
placement and build flags; FLD additionally used the opacity table and
radiation field. Every timed FLD step converged without backup.

## Figure 11 caption draft

Final-source weak scaling on XD2000 for HD (circles), MHD (squares), and
MHD+FLD (triangles). Each MPI rank advances one 64³-cell block; 112 ranks
run per active node. The left panel shows zone updates per second per rank,
and the right panel shows efficiency relative to the one-node median. Symbols
are medians of three independent runs; bars span their observed minima and
maxima. The same periodic local state, cell width and fixed time step are
used at every size. The FLD curve uses native Newton–FGMRES+MG with strict
convergence targets. [Update with the 20-node point after validation.]

## Abstract and Summary values

Current validated ten-node weak-scaling efficiency: HD 95.0%, MHD 96.1%,
MHD+FLD 92.5%. The 20-node headline value is **pending measurement**.
The final-solver table-EOS cost ratios are 5.78× (one rank) and 5.30×
(eight ranks). These are fresh measurements, not carried over historical
values. The separate ideal-gas control gave 16.37× and 15.30× under
different physics and build conditions.
