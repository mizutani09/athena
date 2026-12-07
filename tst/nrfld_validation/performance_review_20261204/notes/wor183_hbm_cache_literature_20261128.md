# WOR-183/WOR-185: XD2000 HBM/cache and literature follow-up

Date: 2026-11-28 (JST)

This follow-up keeps table-free FMG and MGI at two pre- and two post-smoothing
sweeps. The production priorities still come from the rank-wise measurements
of the 3-D protostellar-collapse and convection restarts. The controlled
`64^3` one-MeshBlock/rank problem is a cost comparison, not a surrogate for
either application.

## Compute-node topology and cache budget

XD2000 compute node `cna208` (Slurm job 350685) reports two Xeon CPU Max 9480
sockets, 112 physical cores (224 SMT threads), and eight NUMA nodes. Each NUMA
node has 14 physical cores and about 16 GiB of memory. The NUMA distance is
10 within a domain, 14 across domains on the same socket, and 23 across
sockets. This is the HBM-only SNC4 layout described by Intel, so a separate
DDR/HBM placement experiment is inapplicable here. The login-node topology is
different and must not be used to select compute-node placement.

One double-precision `64^3` scalar field occupies 2 MiB before ghost cells.
The 9480 has 112.5 MiB L3 per socket, split among four SNC domains, so the
nominal L3 budget is about 28 MiB per 14-core domain. A coefficient array plus
multiple solution, residual, and Krylov fields per rank cannot all remain in
that domain's L3. For `32^3` production blocks a scalar field is only 256 KiB,
but many active blocks and arrays share the same cache. This is a capacity
estimate, not evidence that a particular kernel is bandwidth bound.

Intel's [Xeon Max architecture description](https://www.intel.com/content/www/us/en/developer/articles/technical/xeon-scalable-processor-max-series.html)
and [HBM profiling recipe](https://www.intel.com/content/www/us/en/docs/vtune-profiler/cookbook/2025-0/profiling-hbm-performance-on-intel-max.html)
motivate checking local HBM access, cache misses, and remote-socket traffic
before changing data layout. Intel also notes that the 9480 has four 14-core
dies per socket, each attached to HBM, in its
[oneMKL placement guide](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2025-1/choosing-the-best-configuration-and-problem-sizes.html).

## Literature and actionable hypotheses

| Source | Relevant result | Interpretation for this solver |
|---|---|---|
| [Stone et al., Athena++](https://arxiv.org/abs/2005.06651) | TaskList execution overlaps work and communication. | Measure rank waiting and MPI collectives before changing task scheduling. |
| [Tomida & Stone, Athena++ multigrid](https://arxiv.org/abs/2302.13903) | AMR/TaskList multigrid and hybrid MPI/OpenMP scaling are measured for self-gravity. | Preserve its algorithmic comparison controls; Poisson cost does not predict coupled nonlinear FLD cost. |
| [Wibking & Krumholz, Quokka](https://arxiv.org/abs/2110.01792) | An explicit two-moment GPU implementation reports over 250 million HD and nearly 40 million radiation-HD cell updates/s on one GPU, plus 76% efficiency from 4 to 256 GPUs. | Roughly 6.25 HD costs is context, not a target-equivalent comparison: transport, timestep, algorithm, and hardware differ. |
| [Moens et al., MPI-AMRVAC FLD](https://arxiv.org/abs/2104.03968) and [González et al., RAMSES FLD](https://arxiv.org/abs/1504.01894) | FLD work validates coupled terms and uses implicit solves; RAMSES includes 3-D protostellar collapse. | Keep physical tests, conservation, and true residual alongside throughput; compare solver work as well as wall time. |
| [Wittmann et al., stencil temporal blocking](https://arxiv.org/abs/1006.3148) and [Stengel et al., cache model](https://arxiv.org/abs/1410.5010) | Cache reuse and layer conditions determine whether temporal/spatial blocking helps stencils. | Test only after a compute-node cache/traffic profile; HBM and AMR/MPI boundaries may change the payoff. |
| [Sanan et al., pipelined flexible Krylov](https://arxiv.org/abs/1511.07226) and [PETSc PIPEFGMRES](https://petsc.org/main/manualpages/KSP/KSPPIPEFGMRES/) | A flexible one-stage pipeline overlaps reductions with a variable or nonlinear preconditioner; PETSc implements the method. | This is the relevant research path for the present FGMRES. It changes the Krylov recurrence and needs a separate correctness, memory, and true-residual gate. |
| [Stable communication-avoiding GMRES](https://arxiv.org/abs/2303.08953) | An s-step polynomial basis can reduce synchronizations while controlling loss of stability. | The ordinary s-step method cannot simply batch several directions of a variable-MG-preconditioned FGMRES; use the flexible formulation above. |

The existing oneAPI build already uses `-xhost` and `-qopenmp-simd`; an
explicit `-march=native` trial was slower. The previous FGMRES fused-dot and
one-sync trials were also slower. This makes an architecture-only compiler
flag or arbitrary reduction fusion a weak immediate candidate. A profile of
the actual 3-D high-rank path should guide the next code change. VTune 2025.8
is installed on XD2000; the software profile and unavailable HBM counters are
reported below. No bandwidth-bound claim is made from topology alone.

## Locality A/B design

Job 350686 reuses the validated production binaries and restarts. It
interleaves `mgi_first`, `mgi_first_local` (`srun --cpu-bind=cores
--mem-bind=local`), and `mgi_first_local_noimpi` (the same Slurm binding with
`I_MPI_PIN=0`) for two repetitions each of collapse (64 ranks) and convection
(112 ranks). Each run has the same three-cycle window, one warmup step,
physics, 2+2 smoothing where the input requests it, and strict residual gate.
The test changes process placement only; it does not change the FLD solver or
physical discretization. The raw and aggregated outputs are under
`/work/mizutaniks/wor183/runs/application_mgfast_screen_350686/`.

## Result and decision

All 12 runs completed and passed their strict convergence/status checks. The
table reports the median across two repetitions of the maximum rank time per
measured step. The two repetitions contain two measured steps each.

| Case | Placement | Max-rank s/step | FLD solve s/step | Allreduce/step | Max true residual |
|---|---|---:|---:|---:|---:|
| Collapse, 64 ranks | Existing | 8.5216 | 7.2150 | 119.5 | 1.174e-8 |
| Collapse, 64 ranks | Slurm local CPU/HBM | 8.5356 | 7.2241 | 119.5 | 1.174e-8 |
| Collapse, 64 ranks | Slurm local, Intel MPI pin off | 8.6579 | 7.3563 | 119.5 | 1.174e-8 |
| Convection, 112 ranks | Existing | 2.4372 | 1.6022 | 73 | 4.941e-6 |
| Convection, 112 ranks | Slurm local CPU/HBM | 2.4002 | 1.5646 | 73 | 4.941e-6 |
| Convection, 112 ranks | Slurm local, Intel MPI pin off | 2.3903 | 1.5631 | 73 | 4.941e-6 |

The nominal 1.5-1.9% convection improvement is smaller than the baseline's
2.3629-2.5115 s/step repetition range, while collapse is neutral to slower.
No placement override is selected. This is consistent with the ordinary MPI
rank first touch already placing most pages near their cores, but the test
does not measure page residency, so that explanation remains a hypothesis.
The max true residual and collective count are unchanged. A placement-only
run cannot alter the discretization; no new field/conservation comparison is
claimed here. The earlier MGI-first production field and conservation gate
remains the physics evidence for the solver used in these runs.

The practical next gate is a memory-traffic/LLC measurement when hardware
counters are made available, paired with an isolated test of the 3-D
hotspots below. The `64^3` table-free FMG/MGI 2+2 benchmark should remain
fixed during that work.

An initial VTune `memory-access` attempt on convection rank 45 (the rank with
the longest FLD-solve phase in the first locality run) could not collect HBM
bandwidth counters: VTune reported that the sampling driver is unavailable.
Job 350688 was cancelled after this explicit error, before any science step
completed. Hardware bandwidth/LLC claims remain unmeasured.

The software-sampling fallback completed as job 350689 (112 ranks, one
profiled rank, same 3-D convection restart, status 0). VTune reports 10.47 s
CPU time for rank 45, of which 2.35 s is MPI busy wait. Its top sampled
functions are `PMPI_Allreduce` 2.07 s (19.8% of CPU time),
`PMPI_File_read_at_all` 1.21 s (11.6%), `log10` 0.57 s (5.4%), `PMPI_Iprobe`
0.50 s (4.8%), `linearMG::Smooth` 0.45 s (4.3%), and `pow` 0.41 s (3.9%).
The collective file read is restart startup, not per-step solver work. The
`log10`/`pow` samples are consistent with table EOS/opacity conversions, but
the optimized binary lacks source line attribution, so these library symbols
cannot yet be assigned to individual call sites. The rank profile includes
warmup and startup and must not be used as a strict per-step percentage.
These results make MPI synchronization and repeated table transforms concrete
3-D candidates; they do not demonstrate HBM bandwidth saturation. The profile
is stored at
`/work/mizutaniks/wor183/runs/application_mgfast_screen_350689/convection_mgi_first_p112_r0/vtune_rank45.cna069/`.
