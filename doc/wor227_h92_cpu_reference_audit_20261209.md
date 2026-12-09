# WOR-227: H92 OpenACC Multigrid ideas for CPU Athena++

## Scope correction (2026-12-09)

The scientific target is **NR-FLD CPU efficiency**, with multigrid as one
potential contributor. Gravity MG tests below diagnosed the shared boundary
communication path; they are not an optimization target or adoption gate.
Mach 2 and Mach 5 NR-FLD radiative shocks were the first short A/B cases.
The subsequent primary performance geometry is coupled 3-D HD+FLD on a
cubic 4³-block layout; see `wor227_3d_cubic_layout_20261209.md`. The saved
collapse calculation is outside this experiment.

The shock inputs are `inputs/radiation/athinput.nrfld_radiative_shock_mach2`
and `athinput.nrfld_radiative_shock_mach5`. Both use quasi-1D 3D meshes and
the native default FGMRES+MG path. The first XD shock build job `360221`
stopped before running physics because HDF5 headers were absent after a
module purge; dependent job `360222` was canceled. Both fixed and trial
build runners first loaded `hdf5/1.14.5`; job `360228` then showed that the
MPI build needs parallel-HDF5 API `H5Pset_fapl_mpio`. Its dependent job
`360230` was canceled. The runner now loads `hdf5-parallel/1.14.5` for both
variants; `h5pcc -showconfig` reports `Parallel HDF5: yes`. Replacement
builds are `360231` (fixed) and `360232` (trial), in independent directories under
`/work/mizutaniks/wor227/shock_ab_20261209/`.
Both parallel-HDF5 builds completed with Intel 2024.0, Intel MPI 2021.13,
and `-O3`. Their binary SHA-256 values are
`c63017bd82a9851858fc66c80acde6b0070737719d84c424e66147cd0c004a3c`
(fixed) and
`956d006620184f7a4825745a959285c0bb46df42d6d537fe1b647e18fb889a2b`
(trial). The source input SHA-256 values for Mach 2 and Mach 5 are
`cd84fb04f798e98cc8ca79f9846ebeba668d6159d3dfe369205110b0b7a39feb`
and `0f2b39c1e9ced60c4bcd332c045faf693bc1deb32502370a1a8d4bfffc1f8199`.

Short 8-rank A/B jobs `360233` (Mach 2, 12 cycles) and `360234` (Mach 5,
6 cycles) passed. Each case's A1/B1/B2/A2 histories were byte-identical,
all Newton solves converged, and FGMRES calls/iterations matched exactly
(Mach 2: 24 calls, 322 iterations; Mach 5: 15 calls, 118 iterations).
The short Mach 2 FLD solve median B/A was 0.946, but only 10 cycles were
timed. Another job joined the Mach 5 node midway, making its timing
inconclusive. A longer Mach 2 job `360250` ran 200 cycles with the same
co-scheduled 32-CPU job throughout: 400 FGMRES calls and 5210 iterations in
every arm, byte-identical histories, and median FLD solve B/A 0.935.
These jobs do not yet establish end-state field equality: the final restart
binary hashes vary even between repeated fixed-binary runs, and their HDF5
snapshots were written at cycle 0. The next runner writes end-cycle HDF5
profiles and compares their numerical datasets.
Longer Mach 5 job `360252` also completed 30 cycles: each arm had 87 FGMRES
calls, 691 Krylov iterations, converged Newton solves and byte-identical
history. The A1/B1/B2/A2 critical-rank FLD solve times were 54.854, 54.374,
55.629 and 61.920 s. A second 32-CPU job joined during A2, so the resulting
median ratio 0.942 is not a reliable performance estimate. End-cycle HDF5
output was then tested in Mach 2 job `360253` (3 cycles); all nine datasets in
each `prim_x` and `uov_x` file matched exactly across A1/B1/B2/A2. Jobs
`360259` (Mach 2, 200 cycles) and `360260` (Mach 5, 30 cycles) repeat the
longer comparisons while saving end-cycle HDF5 fields for direct checks.
Mach 2 job `360259` completed: every arm had 400 FGMRES calls and 5210
iterations, all Newton solves converged, histories were byte-identical, and
all nine datasets in each end-cycle `prim_x` and `uov_x` HDF5 file matched
exactly at the files' stored precision (physical fields are float32). Its
A1/B1/B2/A2 critical-rank FLD solve times were 27.826, 29.422,
30.347 and 33.187 s (median B/A 0.980). The same 32-CPU job shared the node
throughout, and time increased with execution order; this ratio does not
establish an improvement or regression.

The Mach 5 end-cycle field job `360260` likewise matched all `prim_x` and
`uov_x` datasets at stored precision, with identical Newton/FGMRES counts
and history. Its A1/B1/B2/A2 FLD solve times were 57.910, 63.115, 57.699 and
15.452 s. The co-scheduled 32-CPU job changed between B2 and A2, making the
median ratio meaningless. An attempted one-node exclusive M-test-a job
`360265` was canceled before execution because XD explicitly ignored
`--exclusive` and would have shared the node.

Diagnostic PMPI jobs `360262` (Mach 2) and `360263` (Mach 5) used four cycles
per source, separately from timing A/B. The per-rank median call counts were:

| Case | Variant | Isend/Irecv | MPI_Iprobe | MPI_Test |
| --- | --- | ---: | ---: | ---: |
| Mach 2 | fixed | 41,184 each | 52,294.5 | 52,294.5 |
| Mach 2 | remove probe | 41,184 each | 4,569 | 108,208.5 |
| Mach 5 | fixed | 25,362 each | 184,749.5 | 184,749.5 |
| Mach 5 | remove probe | 25,362 each | 30,195.5 | 1,750,191 |

These counters include all MPI calls in the process. Removing the wildcard
probe did not reduce message count and caused many more `MPI_Test` polls,
especially in Mach 5. Together with unstable A/B timing, this rejects the
one-line removal for adoption. It remains on its separate trial branch for
reproducibility. A second independent trial, branch
`codex/wor227-mg-probe-once-trial-20261209` at `9b5cc01d8` (`src/` tree
`87953c9637b5fc9b416bf9dbc42e605f0179d21f`), retains one `MPI_Iprobe`
per MG receive pass and tests the remaining calls directly. Its first XD
build/diagnostic jobs are `360284`, `360285` (Mach 2), `360286` (Mach 5).
The compiled probe-once binary SHA-256 is
`e5ba95d98c6f58f67751754b1990a17174a840dba3e9bf2c0dfa06dee612e033`.
The M-debug diagnostic jobs `360285`/`360286` waited for resources and were
canceled before execution. Replacement M-test-a jobs `360290`/`360291`
completed. In the same four-cycle Mach 2/5 diagnostic setup, their per-rank
median counts were:

| Case | Variant | Isend/Irecv | MPI_Iprobe | MPI_Test |
| --- | --- | ---: | ---: | ---: |
| Mach 2 | fixed | 41,184 each | 54,266 | 54,266 |
| Mach 2 | probe once per receive pass | 41,184 each | 13,658.5 | 73,196.5 |
| Mach 5 | fixed | 25,362 each | 74,856 | 74,856 |
| Mach 5 | probe once per receive pass | 25,362 each | 57,554 | 406,456 |

The probe-once trial also shifts work into repeated `MPI_Test` polling,
particularly in Mach 5. Its intended reduction in probes is not a robust
FLD efficiency result. It is not adopted and needs no further timing A/B.
The source branch is retained as a documented trial. MG-only diagnostic job
`360303` then isolated the MG share of the all-process counts. Its source is
independent branch `codex/wor227-fld-mg-diagnostic-20261209` at `74b31017f`
(`src/` tree `cb658bea14f16156309f7e16e0741e564d29d366`); binary SHA-256
is `3bb7965a79a254aaa0bcf569fd6801ab57d2afb3422c0104a909af91cf96d1ca`.
It ran on `M-test-a` using Intel 2024.0, Intel MPI 2021.13, parallel HDF5
1.14.5, native FGMRES+MG, and the unchanged inputs above. Every asynchronous
Isend/Irecv and sent byte in the process came from MG boundary or coefficient
exchange in these four-cycle shock runs. Median rank MG sends were 41,184
(Mach 2) and 25,362 (Mach 5); median sent bytes were 977,152 and 614,656.
Median MG shares of all `MPI_Iprobe` calls were 90.2% and 91.1%. Histories
and FGMRES records matched the corresponding fixed-source jobs `360262` and
`360263`. Per-rank/per-level data and the topology limitation are in
`wor227_fld_mg_aggregation_design_20261209.md` and derived JSON under
`wor227_cpu_results_20261209/`. These one-block-wide x2/x3 shock meshes
have few remote block neighbors per peer within one exchange epoch. Thus the
counts do not justify implementing H16/H73 rank aggregation for the Mach 2/5
target, and they do not establish a wall-time bottleneck or speedup. The
donor's fused GPU exchange path cannot be copied into the CPU task-list.

A fixed-source `-O3 -pg` CPU profile was built in XD job `360317` (binary
SHA-256 `fb523dab0d13cdf5c807b4bbd4fa61a2bebf2ff1e089f167ff01c183a2806741`).
Job `360317` completed the short Mach 2 profile but failed when the Mach 5
run could not open the shared input path. A separate run job `360324` used
the same binary with per-rank input copies and completed Mach 2 for 200
cycles and Mach 5 for 30 cycles. Newton/FGMRES convergence and counts
matched fixed-source jobs `360259`/`360260`; history differed only in
near-zero transverse momentum/kinetic-energy columns. The median eight-rank
`gprof` flat self-time percentages were `linearMG::Smooth` 20.8%/38.0%
(Mach 2/5), MG send 15.9%/9.7%, and same-level unpack 13.3%/6.7%.
Instrumentation inflates frequent-call cost and does not include MPI wait
in its denominator, so these are candidate-locating observations, not a
wall-time breakdown or measured speedup. See the design note and derived
`mach2_gprof_360324.json` / `mach5_gprof_360324.json` for details.

This branch starts at the published computation source
`54494e9ee31c8abf87e2a7b9429748516383dd5d` (`src/` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`). It is an independent
profiling branch. No donor source has been copied into Athena++ and no
publication source or saved calculation was changed.

## Read-only donor inventory

The local donor folder is
`/home/kosuke/simulation/test/athenapp-claude-H92-openacc/`. It has no `.git`
directory. Its 709 regular source/document files plus 110 directories match
the PDF's 819 archive entries by count; 709 Windows `:Zone.Identifier`
sidecars are excluded. The original zip is not present locally, so the PDF's
zip MD5 has not been verified. The source README SHA-256 is
`c5ceb3b592d39fe92bcc8ea5b12320ace48333ff01e2242da8498fec15972ed6`.
The 19-page PDF SHA-256 is
`58e8f1e6c48d6b246ca213326c936e682b1a65321f95592ff858ca024f519c98`.
This branch does not distribute either donor artifact. Verify ownership and
redistribution terms before considering source publication.

The donor's `src/multigrid/multigrid_driver.cpp` has 6,572 lines versus
roughly 2,919 in this Athena++ version. It is a different OpenACC fork, so
whole-file replacement would combine unrelated physical and GPU changes.
The PDF's 55.2 to 0.739 seconds per step comparison is for its Miyabi-G
GXM82 GPU configuration. It is not a CPU prediction.

| Donor idea | CPU relevance in this Athena++ | Next check |
| --- | --- | --- |
| H48, avoid constructing NVTX arguments when profiling is disabled | Donor CPU builds execute it; this Athena++ tree has no `src/utils/nvtx.cpp` or `_nvtxRangePush` call sites | No direct port. |
| H18/H19b, aggregate ordinary boundary and flux-correction messages by peer rank | General MPI idea, but donor activation and queue flush are under `_OPENACC` | Measure ordinary boundary share first; if material, design a CPU-specific opt-in transport. |
| H16/H73, aggregate MG messages by peer rank and process arrivals by rank | Most directly relevant if MG has many small messages; donor implementation is inside its GPU batched MG driver | Count messages and MG time first. Preserve task-list progress/order when redesigning for CPU. |
| H53/H76/H78/H81/H95, cache communication descriptors and invalidate on reallocation | Possible only after a CPU aggregate path exists; stale staging addresses caused a donor bug repaired in H95 | Track mesh/regrid/staging generation and test restart/refinement. |
| H7/H13/H20c and other full-mesh device kernels/async queues | GPU launch and synchronization reductions | No CPU port. |
| Warm start and polynomial smoothers | May change solver behavior and iteration count | Separate numerical-method study, linked to WOR-221. |

In the present CPU tree,
`src/bvals/cc/mg/bvals_mg.cpp` posts one `MPI_Irecv` and `MPI_Isend` per
remote MG neighbor. Its receive task tests individual requests and also
calls `MPI_Iprobe` before `MPI_Test`. Those calls are an investigation target,
not proof of a bottleneck or a safe optimization. The gravity MG and NR-FLD
Schur/MG workloads must be measured separately. The donor's CR diffusion MG
is a third, distinct path.

## XD baseline setup

The unmodified source was staged under an independent
`/work/mizutaniks/wor227/cpu_mg_54494_20261209/` directory. Source tar
SHA-256: `68c55290b01aae4a2f25fb06d65e9dd2f66991b318fd3653610c5c349227c0f4`.
The tar includes the initial benchmark script but no donor files. M-debug was
chosen for a short 8-rank shared-node pilot. The first gravity attempt
`359986` exposed a runner error: its input lacked a `<performance>` block,
so a command-line override of that block was rejected before physical work.
Its dependent jobs `359990` and `359994` were canceled. The corrected runner
appends the block to the independent input copy and records its hash. The
second gravity attempt `359996` found another runner issue: Athena++ permits
command-line changes only to parameters already present in the input, and
the original Jeans input had no `output1/dcycle`. Jobs `359997` and `359998`
were canceled. The runner now inserts each missing output parameter into its
independent input copy before applying runtime overrides. The next sequence
is gravity `360003`, FLD `360004`, diagnostic-only PMPI call counts `360005`.
The ordinary timing jobs do not load the PMPI interposer.
The actual performance must be interpreted with shared-node contention;
paired repeated timing on a suitable allocation is needed before a speed
claim. The scripts and individual job directories record build, binary,
input, runtime arguments, module and output hashes.

## Completed pilot and first trial

All three corrected M-debug jobs completed: gravity `360003`, NR-FLD `360004`,
and diagnostic PMPI counts `360005`. The first two used the unchanged `src/`
tree `62db17d416cd7f2e733b134d95f939a7c33746cf` at commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`. The gravity and NR-FLD binary
SHA-256 values are `055a1aa9ed813398bfab3e7caf8f4624ffe27914e01cb288efa0ac47b5c25f06`
and `0010018297f37946ac83002b9897f0b272046b2f70b8653e63d0092745c85c21`.
Their effective input SHA-256 values are respectively
`55fd0314264443bdc8ac42f2bfb5e65c7cb82e22b8aef32a289171074f0f2da6`
and `9bbea59908076db914dd94498e955fd1327e2401761e729f7c5fb601976983f3`.
Intel 2024.0 and Intel MPI 2021.13, 8 ranks, one thread per rank, `-O3` were
used on a shared M-debug node.

| Case | Measured cycles after two warmup cycles | Median rank wall time | Dominant section |
| --- | ---: | ---: | ---: |
| Jeans 3D, gravity MG | 10 | 5.145 s | gravity solve 4.977 s |
| NR-FLD diffusion AMR interface | 6 | 0.417 s | FLD solve 0.368 s |

PMPI counted all calls in the diagnostic gravity process, not MG calls in
isolation. Over six cycles each rank posted 798,048 Isends and Irecvs,
about 40.8 MB each way. `MPI_Iprobe` and `MPI_Test` counts matched on every
rank; their median count was 2,301,493.5 per rank. This supports testing the
one-line removal of the wildcard probe immediately before `MPI_Test` in MG
receive handling. It does not establish that the probe consumes a material
fraction of solve time.

The isolated trial is branch `codex/wor227-mg-iprobe-trial-20261209` at
`e057db2ce4b74e25da0368a100fa955171b7682d`, `src/` tree
`055bbc08c03de4e2d721de0dd836cc70ef81916c`. Its sole source change is
removing that MG `MPI_Iprobe`; no donor code is used. The staged source is
`/work/mizutaniks/wor227/mg_iprobe_e057db2_20261209/source`. Jobs `360018`
(gravity) and `360019` (dependent NR-FLD) build the trial separately and run
the baseline and trial binaries in A1/B1/B2/A2 order with identical effective
input and runtime settings. Their results must be checked before any adoption.

The 12 donor files directly associated with H16/H18/H19b/H73 and follow-on
MG caches have SHA-256 values in `doc/wor227_donor_file_manifest_20261209.sha256`.
This manifest contains hashes and relative paths only. The donor tree includes
Athena++'s BSD 3-Clause `LICENSE`, but the provenance and redistribution terms
of the colleague's modifications are not established by that file alone. The
trial source was written independently from the behavior observed in the CPU
code; no donor source is in either working branch.

The short paired jobs both passed. For gravity job `360018`, all four history
files were byte-identical and the A1/B1/B2/A2 critical-rank gravity solve
times were 2.581, 2.280, 1.985, and 2.551 s. The two-run median ratio B/A was
0.831. For NR-FLD job `360019`, all four history files were byte-identical,
but FLD solve times drifted with run order: 0.300, 0.314, 0.350, and 0.388 s.
The median B/A ratio of 0.965 is not evidence of a stable FLD speedup.
Gravity and NR-FLD trial binary SHA-256 values are respectively
`0802c75ee67e8c7d3ffd943e933e9c37bba96802ba7a9f04248f9b216a009162`
and `3b5a72073f5ba43ab6814e5550cf20499f86a74c2448e1a5d389c492109b4f1f`.
Longer runs using the same binaries
are jobs `360031` (50-cycle gravity) and `360032` (200-cycle NR-FLD, dependent).
Both completed and all four histories were byte-identical within each case.
The 50-cycle gravity critical-rank MG solve times in A1/B1/B2/A2 order were
27.328, 28.255, 27.175, and 15.357 s. This large drift reverses the short
run's apparent speedup, so the shared-node gravity timing cannot support a
speed claim. The 200-cycle NR-FLD solve times were 10.567, 9.946, 9.671, and
10.350 s (median B/A 0.938), but the same shared-node limitation applies.
The cluster ignores `--exclusive` on M-debug, and the user's M-test jobs are
currently subject to a per-user QOS job limit. A dedicated-node A/B remains
needed for a performance decision. Attempted exclusive job `360043` was
canceled before execution after Slurm reported that it would run shared.

An independent local two-rank check used Open MPI 4.1.6 and GCC 15.2.0,
`--prob=jeans --coord=cartesian --grav=mg -mpi --cxx=g++ --mpiccmd=mpicxx
--cflag=-O2`. Both variants completed 12 cycles with the same effective
input SHA-256 `55fd0314264443bdc8ac42f2bfb5e65c7cb82e22b8aef32a289171074f0f2da6`.
Baseline/trial binary SHA-256 values were
`ebfcbb8ae9bff7b687d31536b4c3d49b08e6d66f7791eeffe6dbc1c7deb80d14`
and `0ea6b5d728b80523262769dff8b47aa49b9d219d6c5ec02c05999485688a54eb`.
Their Jeans history files and `jeans-errors.dat` were byte-identical. This
checks progress and numerical agreement with a second MPI implementation;
one local execution is not a performance comparison.

**Current disposition:** keep the one-line change on the trial branch. The
8-rank Intel MPI and 2-rank Open MPI checks support correctness on these
short cases. A quiet M-debug 200-cycle NR-FLD diffusion A/B job `360213` had
only its own 8-rank allocation in every before/after snapshot: critical-rank
FLD solve times in A1/B1/B2/A2 order were 4.581, 4.356, 4.354, and 4.547 s
(median B/A 0.954). Histories were byte-identical. This is evidence for the
small diffusion case, not yet for Mach 2/5 shocks. Before adoption, compare
Mach 2/5 FLD time, Newton/FGMRES/MG iterations, residuals, histories and
fields using paired runs. The published/working paper source stays unchanged.
