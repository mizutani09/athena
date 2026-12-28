# SQUID >64-node feasibility gate, 2026-12-29

This uses the fixed WOR-229 publication HD binary and input, 64 ranks/node,
one 64^3 MeshBlock/rank, and no source or solver-default changes. Its remote
stage is `/sqfs/work/K2513/u6c645/wor229_20261210/above64_20261229`.
Each gate runs one warm-up plus one timed HD step with a 120-second inner
timeout and a four-minute PBS request. A gate succeeds only with exit 0,
the cycle-limit marker, and all `64*nodes` rank timers. The script records
input/binary hashes, compiler, MPI, modules, nodefile, geometry and elapsed
times. It writes `FAIL` for an unsuccessful gate; no full calculation is
automatically launched. The maximum requested resource is `nodes/15`
node-hours per gate, including scheduler overhead.

Previously, 65-node/64-rank HD finished, but 128-node/64-rank HD stalled in
two allocations. Several 76-rank/node configurations between 65 and 96
also failed. An independent MPI program sometimes succeeded above 64 nodes.
These observations do not establish a hard 64-node limit. Start at 96 nodes;
based on its receipt, decide whether to test 128 or a smaller intermediate.
Only a passing gate can motivate a 90-step trio scaling run.
The separately generated full job has per-variant HD/MHD/FLD inner limits
of 90/120/240 seconds and a ten-minute PBS limit. At 96/128 nodes its
maximum requested allocation is 16.0/21.3 node-hours; normal completion
should use substantially less. A failed variant stops the trio, preserving
its logs. Do not count a partial trio as a complete scaling observation.
