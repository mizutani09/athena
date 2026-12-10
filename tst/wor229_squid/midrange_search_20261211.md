# SQUID 65–126-node adaptive scaling search

The fixed paper binaries/input and 76 physical ranks/node are unchanged. At each candidate node count, first run a short HD 2-step completion gate (one warm-up plus one timed step). Its `mpirun` has a 180-second timeout and its normal SQUID job has a 5-minute wall request. Only a passing gate is eligible for a full HD/MHD/MHD+FLD 90-timed-step job. The full job uses the established 45-minute wall request with inner caps of 240 s for HD, 360 s for MHD and 2,400 s for MHD+FLD so an initialization hang cannot consume the entire request. A full run still retains valid slow measurements such as the previous 32-node allocation, whose HD/MHD/MHD+FLD times were below these caps.

Start at 96 nodes (7,296 ranks), between the successful 64 nodes and unsuccessful 128 nodes. If it passes, test upward at 112; otherwise test downward at 80. Choose later candidate sizes adaptively to narrow the passing/failing bracket. The gate checks completion and actual rank placement; do not infer a hard rank limit from one pass or failure. The grid has one 64³-cell MeshBlock/rank, with a factorization of `76 × nodes` selected for a nearly cubic 3D domain. Some prime node counts require a strongly elongated one-block/rank domain; 127 nodes is excluded from the comparable scaling series. This is a search for a workable *configuration*, not proof of a monotone machine limit.

At the 3-minute inner cap, an unsuccessful candidate uses at most `0.05 × nodes` node-hours of run time, plus scheduler startup/cleanup. The 5-minute PBS request is `nodes/12` node-hours; at 96 nodes this is 8 node-hours. The 256/512-node requests remain held. Do not submit multiple untested large candidates together.

Create a job script with `python3 tst/wor229_squid/make_midrange_pbs.py probe N` or `full N`. `full76_layout.sh` records the exact geometry. After a job exits, `archive_midrange_job.sh probe|full N JOBID` saves logs and hashes in a job-specific archive. Successful full archives are consumed by `summarize_full76.py` and `plot_full76.py` without altering the fixed source or solver defaults.

| Candidate | Ranks | Blocks (x,y,z) | Gate job | Gate result | Full job | Full result |
| ---: | ---: | --- | --- | --- | --- | --- |
| 96 | 7,296 | 19×16×24 | `1881386.sqd` | queued 2026-12-11 08:51 JST | — | — |
