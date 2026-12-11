# SQUID 128-node MPI stall: expert handoff

## One-paragraph question

With Athena++ fixed publication source `54494e9ee31c8abf87e2a7b9429748516383dd5d` (`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`), SQUID Intel MPI 2021.11 runs normally through 64 CPU nodes/4,864 ranks, but two 128-node/9,728-rank HD attempts made no timestep progress. All ranks launched and consumed CPU; a sampled stack was in the first `MPI_Allreduce` in `Mesh::NewTimeStep()` called by `Mesh::Initialize()`. Both default collective selection and `I_MPI_ADJUST_ALLREDUCE=1` (recursive doubling) behaved this way. A standalone four-double Allreduce returned on rank 0 in 4.7 s at the same rank count, but `MPI_Finalize` then stalled. Is this a known Intel MPI/NQSV/libfabric scaling or configuration issue at this rank count, and how can we identify ranks that have not reached a collective?

## Fixed reproduction

- SQUID CPU normal class, 128 nodes, 76 physical cores and MPI ranks per node, 9,728 ranks total; one 64³-cell MeshBlock/rank, global 19×32×16 blocks / 1216×2048×1024 cells, periodic 3D repeated-unit-cell problem.
- `BaseCPU/2025`, Intel `icpx` 2023.2.4, Intel MPI 2021.11, HDF5/1.12.3.mpi. `OMP_NUM_THREADS=1`, `I_MPI_PIN=1`, `I_MPI_PIN_DOMAIN=core`; launch `mpirun -hostfile "$PBS_NODEFILE" -np 9728 -ppn 76`.
- HD executable SHA-256 `44d6528d984b993efe80e7c66b116e8e81d93082a87daff5aee9141700544a4b`; input SHA-256 `36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`. The 64-node job used the same binary/input and completed 91 cycles.
- The relevant source call is `MPI_Allreduce(MPI_IN_PLACE, dt_array, 4, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD)` in `src/mesh/mesh.cpp`, `Mesh::NewTimeStep()` at the end of `Mesh::Initialize()`. No production source/default change was made.

| Job | Setting | Observation | Action |
| --- | --- | --- | --- |
| `1880940.sqd` | Intel MPI default | 2,314 s elapsed, 9,728 rank placement files, zero performance JSONs, empty HD stdout/stderr, no completed cycle; qstat aggregate CPU time ~22.2 million s | Canceled before 45-minute wall limit; raw snapshot saved |
| `1881097.sqd` | `I_MPI_ADJUST_ALLREDUCE=1` | 547 s elapsed, zero performance JSONs and no completed cycle; sampled rank remained in `MPI_Allreduce` | Canceled before 15-minute wall limit; raw snapshot saved |
| `1881154.sqd` | minimal four-double `MPI_Allreduce`, same 9,728 ranks, `I_MPI_ADJUST_ALLREDUCE=1` | Rank 0 printed `ranks=9728 status=0 min0=0 elapsed_s=4.70294239`; job then remained in `MPI_Finalize` until the 5-minute wall limit | Shows the small Allreduce can complete, while MPI finalization does not promptly complete at this scale |

The sampled default-MPI stack was in `impi_bcast_intra_tiny` → `PMPI_Allreduce` → `Mesh::NewTimeStep()` → `Mesh::Initialize()`. The adjusted-MPI stack was in `MPIDI_OFI_Allreduce_intra_direct_recursive_doubling` → `PMPI_Allreduce` → the same Athena++ frames. The different internal paths both showed no progress. One sampled rank is insufficient to decide whether other ranks reached the collective, so this is a location of waiting rather than a proven MPI defect.

## Evidence and immediate constraint

- Raw snapshots: `results/raw/full76_n128_stall_1880940_raw.tar.gz`, `full76_n128_allreduce_probe_1881097_raw.tar.gz`, and `allreduce_min_probe_1881154_raw.tar.gz`. The first includes the full per-rank placement files and qstat snapshot; the second includes `mpi_setting.txt`, qstat snapshot and logs; the third includes the standalone source/binary hashes, rank-0 output, post-run qstat snapshot and scheduler stderr. Archive hashes are in `results/raw/SHA256SUMS`.
- Original successful 1–64-node run archives and per-rank phase/solver CSVs are in `results/raw/` and `results/aggregate/full76_runs.csv`. There is no valid 128-node step time.
- Queued 256-node job `1880941.sqd` and 512-node job `1880942.sqd` are intentionally on scheduler hold (`HLD`) while the 128-node problem remains unresolved. Do not release them based on a timing extrapolation.
- The project has about 10,000 node-hours available. The two canceled 128-node diagnostics used approximately 82.3 and 19.4 requested node-hours by actual elapsed time; point accounting on `usage_view` has lagged.

## Questions for an MPI/SQUID specialist

1. Is there a documented limit or issue around 8,192+ Intel MPI ranks, PSM3/libfabric, or `MPI_Finalize` on this SQUID module combination? Rank 0 completed a four-double Allreduce in 4.7 s, but finalization hung.
2. What is the supported method to check all 9,728 rank states or identify ranks that did not enter the collective? `qattach -c ... 0:<jobid>` sampled job 0, but a single stack cannot establish global state.
3. Which MPI collective/fabric settings or supported alternate MPI module would you recommend testing first? The recursive-doubling preset alone did not help.
4. If the minimal standalone Allreduce passes, what Athena++ or rank-placement diagnostics would most efficiently identify a rank-dependent initialization divergence?

Continue large runs only after a short 128-node test demonstrates completed timesteps, correct rank placement and numerical output. Repeat measurements at 1–64 nodes are a separate valid series.

The sampled minimal-probe stack after the successful Allreduce was `MPIDI_OFI_mpi_finalize_hook()` → `MPIR_Bcast_intra_binomial()` → `MPIC_Recv(source=6144)` → `MPID_Progress_wait()` → `impi_shm_progress()`. This is evidence of a second MPI-wide synchronization problem at 9,728 ranks, not proof that the Athena++ initialization Allreduce has the same underlying fault. After these three diagnostic attempts, no further 128-node experiments were queued; the two larger jobs remain held for specialist review.

## 2026-12-11 midrange boundary result

Short, resource-capped HD 2-step probes at 65, 66, 68, 72, 80 and 96 nodes (4,940–7,296 ranks) all launched and recorded every rank's placement, then produced zero performance JSONs and zero stdout before their 180-second inner timeouts. The identical probe script passed at 64 nodes/4,864 ranks in 10.26 s. A 65-node allocation running that same 64-node/4,864-rank workload also passed in 19.76 s. Thus the observed discontinuity is associated with the extra ranks and/or changed global block layout, rather than the `SC128` execution queue by itself. It still does not prove that all ranks entered the same collective, nor that the same fault caused the 128-node stall. Full receipts, exact layouts and elapsed snapshots are in `midrange_search_20261211.md` and `results/aggregate/midrange_probe_summary.csv`. No 90-step run above 64 nodes was submitted.
