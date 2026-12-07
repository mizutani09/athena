# WOR-187: final-source weak-scaling statistics

## Measurement and validity

The fixed source is commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). The existing
double-precision optimized HD, MHD, and MHD+FLD binaries, source inventory,
and `athinput.weak64` SHA-256 hashes match the archived 30-step Figure 11
campaign. Job-level `input_binary_source.sha256` files contain the exact
hashes. No source, solver, default, or paper TeX file changed.

XD2000 used 112 MPI ranks per active node, 64³ cells per rank, 3-D Cartesian
periodic boundaries and repeated unit-cell physics, fixed `dt=1e-4`, and the
normal native Newton–FGMRES+MG tolerance `1e-8`. Each fresh executable launch
had one warm-up step and 90 measured steps with no history or field output
inside the timed window. Ten independent launches were made for each variant
and node count. All 120/120 launches passed full-rank placement, SHA, timing,
fixed-step, Newton convergence, true linear residual, and completion checks.
No valid run was excluded. All runs used `M-test-a`, `srun --mpi=pmi2
--cpu-bind=cores`, and the module/build conditions archived in the job logs.
The 1-active-node case reserved two exclusive nodes and launched ranks on one.

The separate 90-step MHD+FLD pilots at 1 and 20 nodes both conserved mass to
about `2e-14` relative over 90 steps. Radiation energy changed by `-0.1101%`
at both sizes, as expected from replicated physics. Newton stayed at one
iteration per step. FGMRES stayed at 10 iterations per step at 1 node; at 20
nodes it averaged 9.03, 9.00, and 9.00 in the three successive 30-step
windows. All true linear residuals were below `1e-8`; no backup mechanism was
invoked. The 90-step production series is therefore a valid separate timing
protocol. Its source state and solver work are recorded in
`pilot_90step_summary.json` and the raw pilot archives.

## Results

Each row has 10 valid runs. Time is the maximum rank wall time per step,
reported as the median across launches. The range column contains the actual
minimum and maximum run times. The next column is a **95% bootstrap confidence
interval for the median**, not the range. Throughput is in millions of zone
updates per second per MPI rank. Efficiency is the ratio of the 1-node median
step time to the target-node median step time; the interval independently
resamples both sets of runs. The 1-node efficiency is 100% by definition.

| Variant | Nodes | Time median (s) | Observed range (s) | Median 95% CI (s) | Throughput | Efficiency % (95% CI) |
|:--|--:|--:|:--|:--|--:|:--|
| HD | 1 | 0.0685 | 0.0675–0.0689 | 0.0677–0.0687 | 3.827 | 100.00 |
| HD | 5 | 0.0691 | 0.0688–0.0735 | 0.0690–0.0693 | 3.796 | 99.19 (97.99–99.51) |
| HD | 10 | 0.0695 | 0.0693–0.0699 | 0.0694–0.0697 | 3.774 | 98.61 (97.45–98.89) |
| HD | 20 | 0.0706 | 0.0703–0.0742 | 0.0704–0.0712 | 3.713 | 97.02 (95.80–97.40) |
| MHD | 1 | 0.1738 | 0.1681–0.1767 | 0.1691–0.1746 | 1.508 | 100.00 |
| MHD | 5 | 0.1760 | 0.1735–0.1777 | 0.1745–0.1763 | 1.490 | 98.77 (96.24–99.76) |
| MHD | 10 | 0.1765 | 0.1752–0.1859 | 0.1755–0.1779 | 1.485 | 98.47 (95.69–99.17) |
| MHD | 20 | 0.1772 | 0.1766–0.1790 | 0.1769–0.1782 | 1.479 | 98.07 (95.37–98.49) |
| MHD+FLD | 1 | 1.1982 | 1.1712–1.2531 | 1.1778–1.2143 | 0.219 | 100.00 |
| MHD+FLD | 5 | 1.2803 | 1.2524–1.3057 | 1.2583–1.2887 | 0.205 | 93.59 (91.77–95.66) |
| MHD+FLD | 10 | 1.2951 | 1.2711–1.3083 | 1.2861–1.2996 | 0.202 | 92.51 (90.87–93.99) |
| MHD+FLD | 20 | 1.3039 | 1.2700–1.3178 | 1.2903–1.3145 | 0.201 | 91.89 (89.97–93.49) |

The 20-node MHD+FLD median is above 90% but its lower bootstrap endpoint is
slightly below 90%; a categorical claim that efficiency exceeds 90% is not
supported at the stated uncertainty level. MHD's 20-node efficiency is higher
than HD's in the measurements; this ordering is retained as observed.

MHD+FLD production runs needed one Newton iteration per step, 10 FGMRES/MG
V-cycles per step at 1 and 5 nodes, 9.833 at 10 nodes, and 9.011 at 20 nodes.
The maximum true linear residual across runs was `9.96e-9`, the maximum
nonlinear residual was `1.18e-10`, and there were zero backup or special
linear-acceptance events. Maximum peak rank RSS was 1119, 1174, 1176, and
1178 MiB at 1, 5, 10, and 20 nodes, respectively. The median rank-mean
implicit-solver wall fractions were 58.2%, 60.0%, 60.0%, and 59.6%.

For the ideal-gas/constant-opacity matched MHD comparison, the updated
90-step ratios of median MHD+FLD to MHD step times are 6.89 at 1 node and
7.36 at 20 nodes. The previously completed full-node tabulated-material EoS
and tabulated-opacity matched benchmark remains separate: 3.16 at 1 node and
2.94 at 20 nodes. Those two benchmark families have different physics and
time steps; their cost-ratio difference cannot be assigned to the EoS alone.

## Relation to archived Figure 11

The previous 30-step, three-repeat 20-node efficiencies were 94.33% (HD),
94.94% (MHD), and 90.82% (MHD+FLD). Its additional five MHD+FLD runs at 1
and 20 nodes are also preserved in `../efficiency_replication/`. The new
90-step run medians and confidence intervals supersede them for Figure 11,
without pooling measurement windows. Differences reflect a new timing window
and additional samples under the same fixed code; they do not demonstrate a
source-code speedup.

All ten launches at a given node count used one Slurm allocation. Bootstrap
intervals resample launches and include uncertainty in the 1-node denominator,
but do not fully quantify variation across alternative node allocations.
This limitation should accompany any strong claim about a threshold such as
90% efficiency.

## Paper-ready wording

**Section 4.2:** “Using ten independent 90-step measurements per condition on
XD2000, the final MHD+FLD implementation retained a median weak-scaling
efficiency of 91.9% from one to 20 nodes (112–2240 MPI ranks), with a 95%
bootstrap interval of 89.97–93.49% after resampling both the 20-node timing and
the one-node reference. The corresponding efficiencies were 97.0% for HD and
98.1% for MHD. The implicit radiation solve accounted for approximately 60%
of MHD+FLD wall time.”

**Abstract/Summary value:** 91.9% median MHD+FLD weak-scaling efficiency at
20 nodes; use the interval 89.97–93.49% when reporting uncertainty.

## Files and reproduction

`runs_90step.csv` contains every measured run, including iteration, residual,
backup, memory, and timing diagnostics. `summary_90step.json` and
`figure11_90step_data.csv` contain medians, observed ranges, and bootstrap
intervals. `figure11_90step_bootstrap95.{pdf,svg,png}` uses the existing
Figure 11 visual style with confidence-interval error bars. The six raw
archives retain job scripts, inputs by SHA reference, build/module records,
Slurm placement, logs, and every rank's timing and RSS record.

Reproduce the numbers with `analyze_statistics.py EXTRACTED_ARCHIVES 90` and
the figure with `plot_figure11_statistics.py 90`. The fixed random seed is
20261297 and the percentile bootstrap uses 50,000 draws per condition. Raw
archives remain in the `weak_statistics_20261207` directory and on XD2000.
