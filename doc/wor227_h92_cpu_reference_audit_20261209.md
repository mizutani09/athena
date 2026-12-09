# WOR-227: H92 OpenACC Multigrid ideas for CPU Athena++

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
