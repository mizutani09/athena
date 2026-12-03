# WOR-201: existing timing reuse audit (2026-12-04)

## Decision

No existing data set satisfies the matched **table-EOS MHD-only versus
table-EOS plus table-opacity MHD+FLD** cost question with repeat timings,
step/dt counts, solver work, phase share, and application RSS. A new short
matched run is therefore justified. The prior measurements remain controls
and context, not a substitute for that pair.

| Source | What can be reused | Why it is not the requested final pair |
| --- | --- | --- |
| WOR-20, `wor20_performance_20261022.md` | Eight HD/MHD, ±FLD, ±gravity variants; timing infrastructure and physical-field checks. | WSL shared-host, 32³/16³ MB, 1–4 ranks and short windows. Source and hardware predate the selected XD publication code. Do not quote its seconds or weak efficiency as XD performance. |
| WOR-183, `wor183_paper64_table_simd_20261127.md`, job 350599 | Direct table-free gamma-law MHD vs MHD+FLD, 64³ one rank: 0.122868 vs 0.564054 s/step, ratio 4.59073. Same smooth 3-D box, fixed timestep, uniform magnetic field, seven interleaved trials, true residual about 1.17e-10. | No EOS or opacity table, one rank, different source/solver settings from the current publication review. It does not provide the requested table application ratio or same-physical-time/solver/RSS matrix. |
| WOR-183, job 350313 | Shared table EOS in MHD 0.39973 s/step and HD+FLD 1.08780 s/step on one 64³ rank; FLD-only opacity table. Useful table-cost and memory context. | FLD build is **nonmagnetic**. Its 2.72 cross-build ratio is not the cost of adding FLD to MHD. |
| WOR-183/187 matched weak-scaling figure, jobs 351232/351237/351238/351335 | 1/5/10/20-node timing and efficiency for HD, MHD and nonmagnetic FLD; 20-node medians 0.072280/0.180085/0.967093 s/step and 94.14/96.51/80.78% weak efficiency. | The selected FLD binary is **HD+FLD**, not MHD+FLD. The 5.37 FLD/MHD ratio compares different magnetization. Keep the figure for scaling context only. |
| WOR-185/187 collapse and convection | 3-D fixed-restart FLD rank timing, solver subprofiles, field/conservation/restart screens and application source lineage. | No matched MHD-only trajectory with identical initialization, table, gravity, AMR layout, build and output exists. Convection is nonmagnetic. |

## Planned matched measurement

`run_wor201_table_mhd_matched_xd_20261204.sbatch` builds MHD-only and
MHD+FLD from **one source tree** with the same production table EOS, smooth
periodic 3-D 64³-cell MeshBlocks, nonzero divergence-free uniform B,
VL2/PLM, MPI layout, common user timestep/CFL, output suppression and
compiler/MPI/HDF5 environment. Only the radiation build enables FLD and
its opacity table. The one-/eight-rank, three-repeat short window excludes
one warm-up step. The window is not a long physical simulation or a claim
that the two evolved solutions remain physically identical.

The output `performance_rank*.json` contains rank wall time, active cells,
dt, Newton count and phase timers. Rank-local `/usr/bin/time` records peak
RSS; `stdout.log` contains FGMRES iterations and residuals. The summarizer
reports time/step, time/cell-update, same-physical-interval time, step count,
mean dt, solver fraction, iterations and peak RSS. It rejects unequal user
timesteps or an FLD run without FGMRES work. The existing timer measures
FLD prepare/solve/sync/finish separately; explicit radiation work remains
inside the explicit integrator category, so the implicit-solve fraction is
not the full radiation cost.

WOR-202 is currently Todo. If its convergence-criterion audit changes the
native publication solver, results from this branch remain a pre-change
comparison and any publication headline must be rerun with the adopted
criterion. No Lis backend or new solver algorithm is used here.

The first XD build pilot (355119) stopped before measurement: oneAPI's
`-qopenmp-simd` preset rejects an `ATHENA_ERROR` throw inside the table-MHD
temperature-floor loop. The follow-up applies `-qno-openmp-simd` to **both**
builds after the shared oneAPI preset, leaving physics source unchanged.
Consequently any resulting ratio describes this explicitly recorded compiler
configuration, not the earlier SIMD-enabled WOR-187 binaries. Each Slurm job
builds from its own clean `git archive` copy to prevent concurrent build
artifacts from contaminating the comparison.
Pilot 355120 then built MHD successfully, but stopped at the configuration
receipt step because the MPI executable's `-c` query was launched without
`srun`; Intel MPI requires PMI initialization there. The runner now invokes
that query under `srun`. Neither pilot produced performance measurements.
Pilot 355123 built both binaries, then the MHD-only startup rejected the
input's FLD-only `uov` output variable even though its output interval was
suppressed. The runner now sets both variants' output3 variable to `prim`.
The pilot also exposed that the copied table benchmark enrolled its fixed
user timestep only when FLD was enabled; this benchmark-PGen-only oversight
is corrected so both variants receive exactly the same user dt cap.
Pilot 355127 then built and started both variants at `dt=1e-4`. MHD-only
finished its 16-step trial, but MHD+FLD stopped on its third step when native
FGMRES reached 300 iterations with relative residual `2.66113e-8` against
`1e-8`. This is a solver failure, not a slow timing point. No tolerance,
iteration cap, or solver algorithm is changed for WOR-201. The next matched
short-window pilot uses the same smaller user dt `1e-5` in both variants;
its cost ratio, if converged, must be labeled with that physical interval.

## Completed matched measurement

The convergent `dt=1e-5` M-debug pilot 355128 completed 1-/8-rank,
three-repeat comparisons (6.19×/5.77×). The independent M-test-a job
**355130** completed the same matrix on node `cna017` and is the selected
result: **6.2753×/5.8013×** for 1/8 ranks. It used 15 timed steps per run
and advanced the same `1.5e-4` code-time interval per variant. Every timed
FLD step strictly converged; no non-strict FGMRES acceptance occurred. All
raw rank timers, rank-local RSS, solver stdout, build receipts, source/input
hashes and Slurm accounting for 355130 are archived in
`wor201_results_20261204/`. See
`wor201_matched_mhd_fld_cost_20261204.md` for the full table and limits.
The scheduler ignored `--exclusive` for this one-node request; min/max of
the three interleaved trials are retained instead of claiming exclusive-node
timing. WOR-202 currently recommends no convergence-code change, but its
status is still open and any adopted change requires a publication rerun.
