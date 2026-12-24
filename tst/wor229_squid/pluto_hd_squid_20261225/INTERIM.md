# PLUTO HD SQUID interim handoff (2026-12-25)

The PLUTO HLLC HD series uses the same 3D sine problem, 64³ active cells
per rank, 64 MPI ranks/node, `dt=1e-4`, and 1 warm-up plus 90 timed steps
as the Athena++ WOR-229 HD series. The PLUTO timer synchronizes all ranks
and uses their maximum; the Athena++ publication timer uses rank 0.
The available auto-decomposition runs in `remote_receipts/median_iqr.csv`
should be refreshed before citation. The current `auto_comparison.csv` and
`auto_comparison.png` are diagnostic only: PLUTO chose 128×64×32 local
cells at one node, while Athena++ uses 64×64×64 cells in each MeshBlock.
The controlled 64×64×64 PLUTO series is running separately with `-dec`.

The controlled series has currently reached 10 valid runs at both 1 and
2 nodes. Its medians are 0.39886 and 0.40076 s/step, respectively,
giving 99.53% weak efficiency at 2 nodes. The two pilot allocations
`1955654`–`1955655.sqd` have explicit `valid_recovered` receipts: both
process runs finished correctly, while the PBS wrapper failed after the
timed interval because the script file was replaced during execution.
The remaining allocations use the stable script. The controlled data and
plot are `remote_receipts/cube_median_iqr.csv` and `cube_comparison.png`.
The ten completed 1–2-node allocations consumed 0.407 node-hours by
allocation start/end timestamps. The 4–64-node measurements are queued.

| Nodes | Athena++ HD median (s/step; n=20) | PLUTO HLLC median (s/step; current n) | PLUTO weak efficiency |
|---:|---:|---:|---:|
| 1 | 0.13683 | 0.40185 (10) | 100% |
| 2 | 0.13700 | 0.40399 (10) | 99.5% |
| 4 | 0.13725 | 0.41884 (2) | 95.9% |
| 8 | 0.13744 | 0.40416 (2) | 99.4% |

The 1- and 2-node sets each have ten runs across five allocations; 4 and 8
nodes still have only two runs each. The initial 2-node allocation was
slower than the later allocations; its valid runs remain in the raw inventory
and widen the 2-node IQR. The absolute PLUTO/Athena++ ratio is currently
about 3.0, with compiler and rank-timer differences. Judge final scaling from
the planned 5 independent allocations and 10 process runs per node count.

The [PLUTO FLD paper](https://www.aanda.org/articles/aa/pdf/2013/11/aa21499-13.pdf)
(Kolb et al. 2013, §4.6.4) reports that hydrodynamics took 40–50% of
HD+FLD time for its 1024×64×256 accretion-disk strong-scaling problem
on 64–1024 Xeon E5440 cores with PETSc. This implies a full/HD ratio
of 2–2.5 **for that particular experiment**. The present public PLUTO
archive lacks that FLD implementation, so an HD-only weak-scaling run
cannot test the ratio. The literature finding is contextual, not a
prediction for the SQUID sine problem.

Current HLLC allocations are `1955618`–`1955652.sqd` across 1–64 nodes;
`1955613`–`1955617.sqd` were cancelled HLL jobs. Recheck the SQUID queue
and `runs.csv` before treating any status or sample count as current.
At 0.4–0.43 s/step, 35 allocations with two 91-step processes cost roughly
13 node-hours of measured computation across 1+2+4+8+16+32+64 nodes;
allowing for initialization and variability, about 20–30 node-hours is
a conservative planning range against the ~10,000 node-hour budget.
