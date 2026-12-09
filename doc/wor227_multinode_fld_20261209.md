# WOR-227: multi-node FLD communication pilot (2026-12-09)

## Setup

The fixed paper source is `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(`src/` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). The independent
runner is `tst/wor227_cpu_mg/run_3d_multinode_xd.sbatch` at commit
`fd54d7c1c6078ef738ce15c3584f050cd17d5cdd`. The fixed binary is the
Intel 2024 / Intel MPI 2021.13 `-O3` build from job `360357`, SHA-256
`0145c278b803bc3366f1358b1adfdf229c1151b07f653bcfb1ce48233a14b134`.

The 3-D periodic, coupled HD+NR-FLD benchmark uses native FGMRES+MG, 32³
cells per block, 8³ blocks (256³ cells), `dt=1e-5`, 20 cycles, FGMRES
restart 10 and max 300 iterations. The effective input SHA-256 is
`0466a2b32c2ba12a5947f0a3e6a6155dedcf7bc5f2bd05962553ff7e74d2b697`.
There are no external solver libraries or opacity tables. M-test-a jobs use
64 MPI ranks per node, one thread per rank, 96 GB requested per node. Separate
job directories contain the binary/input/runner hashes, runtime arguments,
module list, rank timings, histories and logs. No production source or restart
was modified.

## Completed two-node jobs

| Job | Source | Nodes/ranks | 19 measured-cycle max-rank FLD solve | Max-rank wall | Newton / FGMRES |
| --- | --- | --- | ---: | ---: | --- |
| `360728` | Fixed | 2 / 128 | 5.891 s | 8.307 s | 20 converged / 20 calls, 155 iterations |
| `360730` | Timed MG diagnostic | 2 / 128 | 6.041 s | 8.455 s | 20 converged / 20 calls, 155 iterations |

The diagnostic source is branch `codex/wor227-fld-mg-diagnostic-20261209`,
commit `41f2876a872bdc729d2e3ce79a73b4e32b9eef1a`, `src/` tree
`973ea5d83035da38bcbe24e717d88b3db0ae30a2`. The two jobs' history
files have identical SHA-256
`ebc39f0475cfd524ddab4ee6033df2ec4c25998110de578e89c741982ee45374`.
The timed binary adds instrumentation overhead and is not a speed comparison.

The diagnostic reports four blocks/rank, median 92 static remote neighbor
edges to 26 peer ranks, and a maximum of 16 edges to one peer. The median
static ratio is 3.54 edges/peer. This is only an upper bound on possible
aggregation: it does not show how many messages to the same peer coexist in
one MG exchange epoch. Over 20 cycles, median/rank MG receive-routine time
is 1.145 s, including 0.587 s in `MPI_Iprobe` and 0.320 s in `MPI_Test`.
This timer excludes time between task-list attempts and includes diagnostic
overhead. The earlier single-node probe-removal trial did not establish a
robust FLD gain, so these values do not justify removing polling calls.

The previous one-node 64-rank 32³-block/8³-block pilot (`360378`, B1) took
7.328 s of FLD solve for 11 measured cycles (12 total), versus 5.891 s for
19 measured cycles here (20 total). FGMRES iterations in the first 12 calls
match exactly; histories aligned by time differ at most `4.33e-11` in
absolute value. The normalized FLD solve time is roughly 0.666 versus
0.310 s/measured cycle. These jobs used different allocations and cycle
counts, so this is an indicative scaling comparison, not a paired speedup
estimate.

## Four-node follow-up

Job `360729` was submitted to M-test-a with four nodes / 256 ranks and a
dependency on successful completion of `360728`. As of this note it is
pending for priority; no result is claimed. The same fixed binary, input,
block layout and 20-cycle settings are requested. A completed result should
be analyzed against `360728`, including strict Newton/FGMRES counts, history
differences, and per-rank FLD/wall times. For an H16-style CPU transport
prototype, first measure actual same-peer messages per exchange epoch and
cross-node share; the static topology count alone is insufficient.

Derived data: `wor227_cpu_results_20261209/multinode_2node_360728_360730.json`,
`mg_timed_multinode_360730.json`, and `mg_topology_multinode_360730.json`.
Raw receipts are in
`/home/kosuke/simulation/athena-wor227-results-20261209/fld_multinode_20261209/`
and `/work/mizutaniks/wor227/fld_multinode_20261209/` on XD.
