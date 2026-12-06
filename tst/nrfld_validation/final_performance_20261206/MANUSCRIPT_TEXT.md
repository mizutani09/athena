# Paper-ready wording from the final-source measurements

**Status:** All 1/5/10/20-node measurements and the table-EOS cost experiment
are complete and validated for the frozen source. A controlled A/B experiment
confirmed a large ideal-gas implicit-solver performance regression caused
primarily by repeated runtime-mode checks inside cell/face loops. The paper
editor should review `COST_RATIO_DIAGNOSIS.md` before adopting the Figure 11
wording as a statement about optimized code performance.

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
At 20 nodes, HD, MHD and MHD+FLD efficiencies were 93.5%, 95.3% and
97.0%, respectively. The 20-node FLD window used 271 FGMRES iterations,
compared with 300 at one node, so the wall-time efficiency also reflects
less solver work per step.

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
convergence targets. The 20-node FLD iteration count is lower than at
one node; the reported efficiency is the observed wall-time ratio.

## Abstract and Summary values

Validated 20-node weak-scaling efficiency: HD 93.5%, MHD 95.3%,
MHD+FLD 97.0%. The FLD value includes a decrease from 300 to 271
FGMRES iterations per 30 measured steps and remains under performance
interpretation review.
The final-solver table-EOS cost ratios are 5.78× (one rank) and 5.30×
(eight ranks). These are fresh measurements, not carried over historical
values. The separate ideal-gas control gave 16.37× and 15.30× under
different physics and build conditions, and exposed an old-to-final
ideal-gas implicit-solver regression. Do not quote those control ratios as
the table-EOS cost or imply that the Figure 11 throughput is optimized.
