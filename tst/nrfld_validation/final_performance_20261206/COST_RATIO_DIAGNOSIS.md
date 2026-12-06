# Why the ideal-gas ratio is much larger than the old table-EOS ratio

The 16.37×/15.30× ratios in `table1_ideal_summary.json` are valid for the
final-source ideal-gas/constant-opacity control, but they are **not** a
remeasurement of the old WOR-201 table-EOS experiment. The old and ideal-gas
controls change the PGen, EOS, opacity treatment, fluid state, fixed timestep,
build SIMD option and node sharing at once. A ratio of two wall times is
sensitive to changes in its MHD denominator as well as its FLD numerator.

| Case | Old table MHD s/step | Old table MHD+FLD s/step | Old ratio | New ideal MHD s/step | New ideal MHD+FLD s/step | New ideal ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 rank | 0.4645 | 2.9150 | 6.275 | 0.1104 | 1.8083 | 16.373 |
| 8 ranks | 0.5710 | 3.3128 | 5.801 | 0.1311 | 2.0062 | 15.304 |

At one rank the ideal-gas MHD run is 4.21 times faster than old table MHD,
while the ideal-gas MHD+FLD run is only 1.61 times faster than old table
MHD+FLD. That unequal change raises the ratio by a factor 2.61. The same
pattern holds at eight ranks (4.36× and 1.65× absolute speedups). The
old/new 15-step FGMRES counts are 93/91 at one rank and 94/91 at eight ranks;
a large increase in Krylov work does not explain the ratio shift.

The one-rank old MHD timer attributes approximately 0.457 s/step to the
explicit integrator, versus 0.112 s/step for the new ideal-gas MHD run. In
contrast, the old and ideal-gas FLD implicit phases are approximately
1.99 and 1.48 s/step. This is an aggregate timer comparison across
different physical and build conditions; it cannot isolate the separate
effects of EOS lookup, SIMD, opacity, source version or node sharing.

The controlled follow-up uses the exact old WOR-201 PGen and input with the
final solver source, material EOS and opacity tables, matched MHD/FLD
build flags, and an exclusive node allocation. Its one-rank four-cycle pilot
converged and gave a **nonpublication** ratio of about 5.85. The final
three-repeat 1-/8-rank numbers will be inserted here when Slurm job 356917
finishes and passes the full validator.
