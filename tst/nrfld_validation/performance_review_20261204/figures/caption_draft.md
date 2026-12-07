# Draft figure captions

The original two-repeat main caption below is retained for provenance.
Use `caption_matched_physics_20261129.md` for the completed matched-layout
three-repeat HD/MHD/FLD figure. Its conserved-history check completed;
the combined candidate's saved-field and 3-D transfer checks remain.

## Main figure: weak scaling

**Figure X.** Weak scaling of the 3-D, table-free 64³-cell-per-MeshBlock
sample on XD2000 with one MeshBlock and one MPI rank per core
(112 ranks/node). (a) Throughput per rank in million zone-cycles/s;
(b) efficiency relative to the same variant on one full node,
`T_1/T_N`. HD and NR-FLD were measured at 1, 5, 10, and 20 nodes;
MHD at 10 and 20 nodes only. NR-FLD uses the opt-in hydro/diffusion
closure build, FMG predictor, FGMRES fallback, and two pre- and two
post-MG smoothing sweeps. Each point is the median of two 30-cycle
runs after excluding one warmup cycle. Whiskers show the observed
two-run range, propagated to efficiency; they are not confidence
intervals. The 10-node runs used a different XD2000 partition from the
other node counts. The 20-node HD and NR-FLD efficiencies are 95.5%
and 75.9%, respectively. The dashed line marks the 90% target.
This figure is provisional pending a final source-matched campaign.

## Supplementary figure: FLD layout and inner-tolerance screen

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

## Supplementary figure: application strong scaling

**Figure Sx.** Strong scaling of fixed 3-D protostellar-collapse and
convection restarts on XD2000. Efficiency is
`[T(R0)/T(R)] × [R0/R]`, using 64 ranks for collapse and 112 for
convection as the reference. Medians of two runs are shown. The
collapse face-fast candidate reduces the 560-rank step time by 19.2%
while retaining three Newton iterations per step and the strict
true-residual gate; its normalized efficiency is slightly lower because
the local work is faster. The 64-rank collapse reference occupies a
partial 112-core node. The face-fast patch was validated against a
frozen conservative source branch and has not yet been merged into the
current local solver tree.

## Before submission

1. The FLD source-matched, three-repeat 1/5/10/20-node screen is
   complete on one queue. For a three-physics main figure, rerun
   HD/MHD with the final selected source and matching layouts.
2. Add MHD at one and five nodes if a three-physics efficiency panel is
   desired; otherwise retain the throughput-only MHD comparison.
3. Verify the final 20-node FLD case against exact nonlinear residual,
   conserved histories, and saved fields. Record total Newton and
   FGMRES work so changes in iteration count are visible.
4. If a topology-optimized 20-node layout is adopted, show its
   MeshBlock factorization in the caption and run HD/MHD with the
   same layout. Avoid silently combining layout changes with source
   changes.
