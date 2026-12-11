# 32-node timing anomaly, job 1881143.sqd

The four fixed-source, 76-rank/node SQUID allocations at 32 nodes all completed 90 timed steps per variant. Job `1881143.sqd` took 1,952.65 s elapsed, versus 296.79–302.62 s for the other three jobs. Its MHD+FLD complete-step time was 17.251 s, versus 2.523–2.534 s. This valid slow run remains in every arithmetic mean and in the full-range plots.

| Metric | Slow 1881143 | Other three 32-node jobs |
| --- | ---: | ---: |
| HD s/timed step | 1.521 | 0.140–0.141 |
| MHD s/timed step | 2.491 | 0.300–0.302 |
| MHD+FLD s/timed step | 17.251 | 2.523–2.534 |
| MHD+FLD FLD solve, 90 timed steps | 1,429.14 s | 166.64–168.13 s |
| MHD+FLD FGMRES iterations, 91 solves including warm-up | 1,026 | 1,026 |
| Maximum printed true relative residual | 9.9231e-9 | 9.9231e-9 |

The four jobs have identical input and all three executable SHA-256s, module lists and 19×16×8 block layout. Every variant on every job had 2,432 rank placement files, exactly 76 ranks per node, and exactly one unique CPU ID per rank covering CPU IDs 0–75 on each host. The slow allocation's host set does not overlap any simultaneously running WOR-229 job. It ran concurrently with other successful jobs in separate allocations.

Per-rank performance JSONs show the slow job's MHD+FLD wall time was 1,552.5–1,552.6 s across all ranks. The FLD phase was 1,332–1,429 s across ranks, compared with 161–168 s in normal 32-node runs. This wide slowdown is consistent with repeated synchronization waiting for one or more slow ranks, and is not specific to the radiation solver: HD and MHD were also slow.

One host, `cpu3618`, stands out in the slow allocation. Its median HD explicit-integrator time across its 76 ranks was 50.03 s (range 23.61–85.76 s), while the median host in the same allocation was about 12.06 s. In MHD, `cpu3618` had the largest host median at 156.03 s. This points to an allocation/host-level straggler, but the available timers cannot distinguish a slow CPU node, fabric/network issue, operating-system interference or another cause. No contemporaneous node health or fabric counters were captured. The scheduler or system administrator would need those records to establish the root cause. The result must not be dropped from the published arithmetic mean without a prespecified exclusion rule; the median and full range are reported alongside it.

Reproduction inputs: `results/raw/full76_n32_1881143_raw.tar.gz` and the three normal 32-node archives. Summary: `results/aggregate/full76_runs.csv`, `full76_jobs.csv`, `full76_summary.csv`. The 128-node MPI stall is a separate diagnosis in `handoff_128node_mpi_20261211.md`; no shared cause is assumed.

For the center: inspect the node-health, CPU frequency/thermal, competing workload and fabric/error records for `cpu3618` and the other hosts of job `1881143.sqd` from 2026-12-11 00:59:02 to 01:31:35 JST. This is the missing evidence needed to distinguish a host-local slowdown from network-wide waiting. The issue should not be described as a demonstrated hardware fault on `cpu3618` based on these timers alone.
