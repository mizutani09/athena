# Weak-efficiency interpretation and repeat check

The earlier 80.78% and the final-code 90.82% are both ratios of
three-run **medians**, `median(T_1 node) / median(T_20 nodes)`, not
averages of many launches. Their workloads differ:

| Campaign | Radiation build | Solver setting | Timed steps | Median 1 / 20 node s/step | Weak efficiency |
| --- | --- | --- | ---: | ---: | ---: |
| WOR-183/187 selected sample, 2026-11-29 | nonmagnetic HD+FLD, `hllc_fld`, experimental hydro/diffusion closure | FMG predictor, MG 2+2, FGMRES inner target `1e-5` | 29 | 0.7812 / 0.9671 | 80.78% |
| Final paper source, 2026-12-06 | magnetic MHD+FLD, `hlld_fld` | native Newton–FGMRES+MG, true linear and nonlinear targets `1e-8` | 30 | 1.1854 / 1.3051 | 90.82% |

The old row is sourced from
`../../performance_review_20261204/figures/sample_combined_weak_runs.csv`
and `../../performance_review_20261204/notes/wor187_source_handoff_20261130.md`.
The old executable's XD configure log
`/work/mizutaniks/wor183/five_x_hydro_diffusion_20261128/configure_hydro_diffusion.log`
explicitly reports `hllc_fld` and magnetic fields OFF. The new row is
from `../analysis/figure11_runs.csv` and the saved build configuration
`../build_configs/mhd_fld.config.txt` (magnetic fields ON). Both used
112 ranks per active XD2000 node and the elongated 7×4×(4,80) block
grid at 1/20 nodes. The previous 20-node calculation has a shorter
absolute step time under its different physics and experimental solver
settings. The higher percentage in the new Figure 11 is not a
same-workload speedup.

The three final-code MHD+FLD times were 1.1854, 1.1573 and 1.2671
s/step at one node and 1.2923, 1.3283 and 1.3051 s/step at twenty.
Their ratio of arithmetic means is 91.95%; their ratio of medians is
90.82%. Propagating the observed minima and maxima gives 87.12–98.05%,
which is a range of recorded runs, **not** a confidence interval.
Furthermore, measured FGMRES work falls from 300 to 271 iterations
over 30 steps between 1 and 20 nodes. The reported wall-time efficiency
therefore combines communication, local compute and changing solver
work. The older selected sample's full-run iteration counts were
189 and 146; its timed window was different.

Jobs 357106 (one active node) and 357107 (twenty active nodes) add five
independent process launches per scale with the **same final binary,
input, source hash, node placement, solver settings and timing window**
as Figure 11. These are a supplementary stability check and do not
silently replace the published three-run Figure 11. The analysis script
validates all ranks and combines the eight windows per scale. Its
bootstrap interval is descriptive because the two node allocations
are not randomized or paired.

Both jobs completed, and all ten new windows passed the all-rank timing,
fixed-timestep and convergence checks in `analyze_replication.py`. With
the original three windows, the eight-run medians are 1.1880 s/step
at one node and 1.3091 s/step at twenty nodes. Their ratio is **90.75%**;
the ratio of arithmetic means is 91.97%. The descriptive bootstrap
95% interval for the ratio of medians is 89.40–96.47%, so these runs
support a roughly 91% point estimate without resolving a sharp 90%
threshold. The recorded cross-run range is 87.12–99.30%. Exact run
values and iteration diagnostics are in `replication_runs.csv` and
`replication_summary.json`; both raw archives are retained here.

## Code-side closure audit

The fixed `src/` tree is unchanged by this follow-up. The earlier
release-qualification report records completed general regression on
its explicitly named predecessor tree, while the flag-hoist report
records targeted bitwise field/AMR and matched timing gates for the
three-file source delta. The final-code campaign has 60/60 production
windows passing convergence and timing checks. `SOURCE_VERSION.md`,
the release-qualification header and the dated reproducibility
inventory now identify the later measured tree without pretending
the older broad test suite ran on it. Figure 11's plotted values and
Table 1 remain fixed unless the supplementary repeats reveal a
specific problem.

Remaining decisions are with the author/paper team: whether to adopt
the proposed Figure/Table text, the formal release name/tag/DOI and
external table redistribution terms. No solver edit, new optimization,
strong-scaling campaign or Princeton upstream action follows from
the present code-side evidence.
