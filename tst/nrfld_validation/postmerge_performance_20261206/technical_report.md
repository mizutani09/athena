# FLD paper performance remeasurement after interface-flag merge

## Fixed code and machine

The source is merge commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(`HEAD:src` = `62db17d416cd7f2e733b134d95f939a7c33746cf`). The
independent worktree and the XD2000 source copy were checked against the
462-file `src.sha256` inventory. No solver source or default was changed
for this campaign. All numbers below are from the post-merge build.

XD2000 compute nodes have two Intel Xeon CPU Max 9480 sockets with 56
physical cores each. The runs use one MPI rank per physical core,
`--cpu-bind=cores`, `OMP_NUM_THREADS=1`, `--hint=nomultithread`, double
precision, Intel oneAPI compiler 2025.1.1 and MPI 2021.15. Weak and
matched jobs reserve two nodes for the one-active-node/1-rank cases under
the M-test-a exclusive allocation rule; all tested ranks are placed on
one of those nodes. Job records retain the actual placement and module
list. The ordinary ideal-gas builds use
`mpiicpx -O3 -std=c++11 -ipo -xhost -qopenmp-simd`.

The material-EOS comparison uses the historical WOR-201
`nrfld_performance_table.cpp` PGen from `bb908fa7`, copied only into
isolated build directories. The fixed solver source remains identical.
Both branches of this comparison use
`-O3 -std=c++11 -ipo -xhost -qno-openmp-simd`: the historical table-EOS
error path requires the same no-SIMD flag in both builds. The PGen and
input are saved in `table_overlay/`; the asset, input and binary SHA-256
values, module list and logs are saved in
`analysis/raw_table_overlay_357006_357015.tar.gz`.

## Numerical and timing gates

The short release-build pilot (Slurm 357005) completed for HD, MHD and
MHD+FLD. The FLD run used ordinary Newton–FGMRES with one MG V-cycle per
FGMRES iteration. All measured Newton calls converged after one
iteration, with true FGMRES relative residual at or below the `1e-8`
target and no backup or relaxed acceptance. Its peak 1-rank RSS values
were 227, 296 and 757 MB for HD, MHD and MHD+FLD, respectively. These
short process times are not used as paper performance values.

An output-enabled MHD+FLD pilot (357007) confirmed finite field values
and positive density, pressure and radiation energy after four steps.
The periodic mass drift was `6.03e-15`; gas plus radiation energy drift
was `-1.93e-10`. A separate no-HDF5 run confirmed that the weak timing
setting `output2/dcycle=-1` emits no field file. Full pilot field files
remain on XD; the validation result is in `field_validation_357007.json`.

Each production execution is a new MPI launch. Timing uses the maximum
per-rank `performance_rank*.json` wall interval after one warm-up step;
initialization and final output are excluded. Peak RSS is the maximum
`/usr/bin/time` value over ranks. The three repeats are summarized by
their median, with observed min–max shown in Figure 11. All compared
variants use the same timing convention. Runs failing convergence,
residual, timestep, cell-count, completion, or record-count checks are
excluded by the analysis scripts and recorded as invalid.

## Matched material-EOS cost (WOR-201)

Both variants start from the same gas and magnetic field, use the same
64³ cells/rank, material-EOS table, physical parameters, MPI placement,
and fixed `dt=1e-5`; the FLD variant additionally carries the radiation
field and opacity table. Each valid repeat advances 15 measured steps,
or `1.5e-4` in code time. All 12 production runs in job 357015 passed
the numerical and log checks. The table shows medians of three repeats;
RSS is the maximum over repeats and ranks.

| MPI ranks | MHD s/step | MHD+FLD s/step | Cost ratio | Peak RSS MHD / MHD+FLD (MiB/rank) | FLD solve share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.438 | 1.211 | 2.77 | 293 / 705 | 32.1% |
| 8 | 0.516 | 1.400 | 2.71 | 366 / 776 | 38.6% |

For the same `1.5e-4` physical time, the measured-window wall times are
6.57 versus 18.17 seconds at 1 rank and 7.74 versus 21.00 seconds at
8 ranks. The material-EOS MHD baseline is relatively costly, so this
ratio must not be transferred to an ideal-gas workload. The matched
ideal-gas control is scheduled separately.

## Weak scaling (WOR-187)

The periodic, repeated-unit-cell ideal-gas problem holds cell width,
local sinusoidal physical state, 64³ cells/rank, fixed `dt=1e-4`, and
strict `1e-8` nonlinear/FGMRES targets constant as the domain grows.
Runs use 112 ranks per active node and one 64³ MeshBlock per rank. HD,
MHD and MHD+FLD were measured at 1, 5, 10 and 20 active nodes, with
three independent 30-step process launches at each point. Jobs 357008,
357009, 357010 and 357011 all completed. All 36 windows passed the
numerical, timing and rank-record gates. The source input, job scripts,
per-run CSV and Figure 11 in PDF/SVG/PNG form are included here.

| Physics | Nodes | MPI ranks | Median s/step | Observed range s/step | Million zone updates/s/rank | Weak efficiency | Peak RSS MiB/rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HD | 1 | 112 | 0.0677 | 0.0676–0.0680 | 3.870 | 100% | 350 |
| HD | 5 | 560 | 0.0698 | 0.0686–0.0750 | 3.758 | 97.1% | 397 |
| HD | 10 | 1120 | 0.0703 | 0.0701–0.0705 | 3.727 | 96.3% | 385 |
| HD | 20 | 2240 | 0.0718 | 0.0712–0.0719 | 3.651 | **94.3%** | 391 |
| MHD | 1 | 112 | 0.1689 | 0.1679–0.1719 | 1.552 | 100% | 514 |
| MHD | 5 | 560 | 0.1744 | 0.1743–0.1760 | 1.503 | 96.8% | 563 |
| MHD | 10 | 1120 | 0.1768 | 0.1764–0.1778 | 1.483 | 95.5% | 557 |
| MHD | 20 | 2240 | 0.1779 | 0.1775–0.1789 | 1.474 | **94.9%** | 560 |
| MHD+FLD | 1 | 112 | 1.1854 | 1.1573–1.2671 | 0.221 | 100% | 1019 |
| MHD+FLD | 5 | 560 | 1.2992 | 1.2867–1.3043 | 0.202 | 91.2% | 1074 |
| MHD+FLD | 10 | 1120 | 1.3035 | 1.2976–1.3555 | 0.201 | 90.9% | 1078 |
| MHD+FLD | 20 | 2240 | 1.3051 | 1.2923–1.3283 | 0.201 | **90.8%** | 1079 |

The 20-node FLD median is 0.2009 million zone updates/s/rank. Its
three-repeat efficiency range, including observed variation in the
1-node denominator, is 87.1–98.1%; the 90.8% median should not be
presented as a precise threshold guarantee. In every FLD repeat, each
measured step converged in one Newton iteration. The 30-step FGMRES
totals were 300, 300, 286 and 271 at 1, 5, 10 and 20 nodes,
respectively, with one MG V-cycle per FGMRES iteration. The largest
recorded true linear relative residual over all repeats was
`9.96e-9`, below the unchanged `1e-8` target; the largest final
nonlinear maximum residual was `1.17e-10`. Backup and special linear
acceptance counts were zero. Peak FLD RSS rose from 1019 MiB/rank at
1 node to 1079 MiB/rank at 20 nodes. The median rank-mean implicit
solver fraction was 58.8%, 60.9%, 59.4% and 60.0% by node count.

At 112 ranks, the MHD+FLD/MHD step-time ratio is 7.02; at 2240 ranks
it is 7.34. These are weak-scaling points with global implicit
communication and should not be conflated with the 1/8-rank matched
cost ratios in Table 1.

For context, the earlier pre-fix `c1601bde` campaign reported 3.115
and 3.211 s/step for MHD+FLD at 1 and 20 nodes, compared with 1.185
and 1.305 s/step here. The fixed source differs in three solver files
containing the merged interface-flag hoist. This cross-job comparison
supports a large absolute speed recovery, but its runs occupied
different XD allocations and used a different field-output setting;
it is not a paired hardware A/B estimate. The new 20-node weak
efficiency is lower in percentage than that old result because the
one-node compute time fell substantially.

The separate **80.78%** historical number is from the 2026-11-29
WOR-183/187 selected *nonmagnetic HD+FLD* sample, not the pre-fix
MHD+FLD row above. That sample used `hllc_fld`, the experimental FMG
predictor/MG 2+2 path, an inner FGMRES target of `1e-5`, and 29 timed
steps. Its three-run medians were 0.7812 and 0.9671 s/step at 1 and
20 nodes. The present magnetic `hlld_fld`/native FGMRES/strict `1e-8`
row has 30 timed steps and medians 1.1854 and 1.3051 s/step. Thus the
higher 90.82% percentage does not indicate a same-workload absolute
speedup; the older selected workload had a shorter 20-node step time.
Both percentages are ratios of three-run **medians**, not averages of
many samples. The ratio of the current arithmetic means is 91.95%,
while the observed min/max cross-range is 87.12–98.05%. The 300 to
271 FGMRES iteration change across current node counts also means the
wall-time efficiency includes changing solver work. Five additional
valid runs per scale give eight-run medians of 1.1880 and 1.3091
s/step, or **90.75%** weak efficiency. The ratio of eight-run means is
91.97%; descriptive bootstrap resampling gives a 95% interval of
89.40–96.47% for the median ratio. These supplemental runs support
the roughly 91% point estimate but do not establish that efficiency
exceeds a sharp 90% threshold. They do not replace Figure 11's
original three-repeat series; see `efficiency_replication/`.

A separate fixed-source **HD+FLD** control has now tested the
nonmagnetic `hllc_fld` path with the same native Newton–FGMRES+MG
solver and `1e-8` true linear/nonlinear targets. Its 12/12 production
windows passed all-rank and convergence checks. At 1, 5, 10 and 20
XD2000 nodes, three-run median step times were 0.9726, 1.0917,
1.0385 and 1.0617 s; weak efficiencies were 100.0%, 89.1%, 93.7%
and **91.6%**. The 20-node value is close to the corresponding
MHD+FLD 90.8%, with 246,910 versus 200,855 zone updates/s/rank.
The HD+FLD FGMRES work changed from 300 to 271 iterations over 30
timed steps between 1 and 20 nodes; the result is full-workload
efficiency rather than a pure communication measure. Output-enabled
pilot fields were finite and positive, mass drift was `3.07e-15`,
and gas+radiation energy drift was `-1.93e-10` over four steps. Exact
data, figure, raw logs and method are in `hd_fld_weak/`. The historical
80.78% HD+FLD campaign is not paired with this strict-solver test.

## Matched ideal-gas control

Job 357012 used the ordinary ideal-gas release binaries on dedicated
M-test-a nodes, at 1 and 8 ranks with three 15-step windows per
variant. All 12 runs passed. MHD+FLD/MHD median step-time ratios are
**4.95** at 1 rank (0.1194 versus 0.5906 s/step) and **5.74** at
8 ranks (0.1296 versus 0.7446 s/step). The implicit solver fractions
are 42.5% and 50.9%; peak RSS is 292/742 and 347/814 MiB/rank for
MHD/FLD, respectively. This recovers the earlier order-of-five ideal-
gas cost estimate after the interface-flag fix. The material-EOS
workload has a more expensive MHD baseline, while its timestep and
physics also differ from the ideal-gas control. Thus the difference
between the two ratios is a workload comparison, not an isolated EOS
effect or a solver-tolerance change.

## Context and limits

Stone et al. (2020, Section 3.6.3 and Figure 33) report Athena++ HD/MHD
throughput and weak scaling for a different blast workload on Cray XC50.
Tomida & Stone (2023) analyze an elliptic self-gravity multigrid solve;
its timing is not a prediction for coupled nonlinear FLD. The present
Figure 11 is an internal HD/MHD/FLD comparison on XD2000, with identical
mesh layout and timing treatment. All post-merge runs passed the checks,
so it supersedes the older, nonmagnetic HD+FLD draft figure.

References: [Stone et al. (2020)](https://arxiv.org/abs/2005.06651),
[Tomida & Stone (2023)](https://arxiv.org/abs/2302.13903).
