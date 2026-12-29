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

## Submitted gate

At 2026-12-29 00:54 JST, job `1969639.sqd` was submitted for 96 nodes
(6,144 MPI ranks; 16×16×24 blocks; global 1024×1024×1536 cells).
At 01:00 JST it was queued in `SC128` with a scheduler planned start of
01:09:28 JST. It is the only new job submitted in this work. The old
256/512-node jobs `1880941/1880942.sqd` remain held and untouched.
The remote submit receipt and script hashes are in the stage root.

After it ends, inspect `probe_n96_0:1969639.sqd/complete.txt`, exit status,
rank-0 stdout, rank timer count, scheduler accounting, and source/binary/input
hashes. A `PASS` permits a separately submitted 96-node full trio. A `FAIL`
requires preserving the receipt and examining whether MPI start,
initialization, the first step or shutdown was reached; do not queue a full
trio. The 128-node gate or an 80-node intermediate is selected only after
reviewing the 96-node outcome. No new result above 64 nodes is claimed yet.

## 96-node outcome and next bounded probe

Job `1969639.sqd` ran at 01:03–01:07 JST and failed the HD gate. The inner
120-second timeout returned 124, `stdout.log` and `stderr.log` were empty,
zero of 6,144 rank timer files were written, and no cycle marker appeared.
The fixed input and HD binary hashes were correct; the nodefile contained
96 distinct hosts. The shell's own start/end stamps span 128.63 seconds,
equivalent to 3.43 node-hours at 96 nodes. The scheduler stderr also says
`Exceeded per-req elapse time limit` after Hydra proxies remained during
cleanup, so the four-minute request limit (6.4 node-hours) is the safer
resource upper bound; billed points have not been independently verified.
The Hydra `upstream closed` messages follow termination and do not by
themselves locate the original wait. The exact receipt is
`probe_n96_1969639_receipt.tar.gz` (SHA-256
`c21b53a8a8aacee75788e1e63ce88ff6a594de56969e27bf4848c667dc7e245f`).
No 96-node full job was submitted.

At 10:28 JST, one 80-node gate (`1970704.sqd`, 5,120 ranks, 16×16×20
blocks) was submitted in `SC128`. It has the same 120-second inner timeout
and a four-minute PBS cap, at most 5.33 requested node-hours. At 10:28 JST
its planned start was 10:45:28. No other new gate or full job was submitted.
If it fails, preserve its receipt and consider the previously passing
65-node/64-rank condition once before spending on any full trio. If it
passes, first run one 80-node full trio and inspect all three variants
before repeats or 128-node probing. The 96-node failure is evidence about
that tested allocation and workload, not a universal node-count threshold.

## 80-node outcome and final bounded control

Job `1970704.sqd` also failed: exit 124 at the 120-second inner timeout,
empty application stdout/stderr, zero of 5,120 rank timers, and 80 distinct
hosts in the nodefile. Fixed input and binary hashes matched. Shell
start/end span 128.41 seconds (2.85 node-hours at 80 nodes), while PBS
stderr again records `Exceeded per-req elapse time limit` and Hydra proxy
errors after termination. The conservative request bound is 5.33 node-hours;
billed points are unverified. Receipt `probe_n80_1970704_receipt.tar.gz`
has SHA-256
`94947d740bbc3c00d8015300d493d1b2a9195e54c017546427455f42a6e1416b`.
No 80-node full calculation was submitted.

To see whether the previously successful minimum above 64 nodes still
works, job `1970790.sqd` was submitted at 10:58 JST for 65 nodes and
4,160 ranks. Its inner timeout remains 120 seconds, but the PBS bound is
three minutes (at most 3.25 node-hours) to limit lingering MPI cleanup.
At 10:59 JST it was queued in `SC128` with planned start 11:15:28.
This is the final planned gate in this sequence. If it fails, stop probing
until the reported MPI/startup issue receives expert guidance. If it passes,
it confirms some >64-node allocations can work but does not justify a
96/128-node scaling point or a universal threshold claim.
