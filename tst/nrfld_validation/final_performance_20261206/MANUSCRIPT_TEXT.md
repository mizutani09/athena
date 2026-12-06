# Paper-ready wording from the final-source measurements

**Status:** The 10- and 20-node measurements are queued. Update the weak-scaling
sentence, Figure 11 caption and Abstract/Summary values after those jobs pass
validation. The ideal-gas cost control below cannot serve as a table-EOS Table 1.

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
run time at five nodes.

A matched one- and eight-rank **ideal-gas, constant-opacity control** using
the same final-source initial fluid state, grid, time step and hardware gave
MHD+FLD/MHD median wall-time ratios of 16.37 and 15.30, respectively.
The corresponding peak resident sets per rank were 288.7 versus 743.1 MiB
and 349.2 versus 810.9 MiB. The implicit solve occupied 80.9% and 81.6%
of the FLD time. This control does not reproduce the previous material-EOS
and opacity-table benchmark; its ratio should be presented separately from
any table-EOS result.

## Figure 11 caption draft

Final-source weak scaling on XD2000 for HD (circles), MHD (squares), and
MHD+FLD (triangles). Each MPI rank advances one 64³-cell block; 112 ranks
run per active node. The left panel shows zone updates per second per rank,
and the right panel shows efficiency relative to the one-node median. Symbols
are medians of three independent runs; bars span their observed minima and
maxima. The same periodic local state, cell width and fixed time step are
used at every size. The FLD curve uses native Newton–FGMRES+MG with strict
convergence targets. [Update with the 10- and 20-node points after validation.]

## Abstract and Summary values

Current validated five-node weak-scaling efficiency: HD 95.3%, MHD 97.0%,
MHD+FLD 96.6%. The 20-node headline value is **pending measurement**.
The matched ideal-gas cost control gives 16.37× (one rank) and 15.30×
(eight ranks); these figures do **not** replace the requested table-EOS cost
result. No historical value has been carried over as a final-source result.
