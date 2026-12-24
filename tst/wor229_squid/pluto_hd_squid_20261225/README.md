# PLUTO HD on SQUID: WOR-229 comparison-only series

The public PLUTO 4.4-patch4 archive has SHA-256
`1ba5527b76d49fdd78ae24dbfbdad085ec83393748f1e618516a9d63bd945787`.
It is held separately at
`/sqfs/work/K2513/u6c645/wor229_20261210/pluto_hd_squid_20261225/PLUTO`.
The archive is a mirror of the public release; the PLUTO radiation module
from Kolb et al. (2013) is unavailable and is not used. Only the isolated
PLUTO copy has the small `instrument.py` wall-timer change to `Src/main.c`.
That file's original SHA-256 is
`27f78327478e93882f5b49010d5a10ff670b6d7d4111fe32193853f8f321e380`
and its instrumented SHA-256 is
`a92655b9111b5954aa01e8c6455286b836356dc8b4f590216fa26c027a43e477`.
The built binary SHA-256 is
`a8167b1b2b6ddbfe333d7854c881d1e8217fef716eb21f1c7e2689c8175232b7`.
`logs/hashes.sha256` on SQUID records binary, input, initializer, and source
archive hashes. Compiler is GCC 8.5.0 through `mpicc -O3 -std=c17`, Intel
MPI 2021.8, `BaseCPU/2025`, one thread and 64 ranks per node with core binding.
Athena++'s existing HD series uses `icpx`, so compiler differences affect
absolute speed ratios.

The benchmark is the paper's 3D periodic HD weak problem: `rho=1000(1+0.05S)`,
`p=600(1+0.02S)`, `S=sin(2πx)sin(2πy)sin(2πz)`, zero velocity, gamma 5/3.
Each rank owns 64³ active cells; domains have the same shape and `dx=1/64`
as Athena++. The default linear reconstruction, RK2, and fixed step
`dt=1e-4` are used. The measured series uses HLLC, matching Athena++'s HD
Riemann solver. `CFL_max_var=1` fixes PLUTO's step, and its stability must be
checked from the successful state evolution. The timer excludes one warm-up
step and reports the maximum wall time over all ranks for the following 90
steps. `-no-write` suppresses field dumps in performance runs. A separate
smoke test retains output and field validation.

Generate inputs with `python3 generate.py`, job wrappers with
`python3 make_jobs.py`. Build with `qsub build.pbs`, pilot with
`qsub pilot.pbs`, and submit `scale_n{1,2,4,8,16,32,64}.pbs` from the
remote working directory. Each scaling allocation contains two independent
process runs; repeat allocations to obtain median and IQR. Reaggregate with
`python3 aggregate.py`, which requires exit 0, 90 timed steps, final time
0.0091, and the allocation completion marker. It preserves incomplete and
failed cases in `runs.csv`; `allocations.csv` records elapsed time and
node-hours once complete; `median_iqr.csv` contains valid runs only, with
weak efficiency `median_T1/median_TN` and throughput per rank.

Build `1955597.sqd` failed because PLUTO setup appended a second
`InitDomain`. The initializer was corrected and build `1955598.sqd` passed.
The 64-rank two-step HLL pilot `1955600.sqd` passed. The 1-rank smoke
`1955604.sqd` passed with positive fields and initial samples exactly
matching the analytic initializer; mass mean changed by only 1.8e-14 over
three steps. HLL 90-step pilots `1955611.sqd` (1 node) and `1955612.sqd`
(2 nodes) are diagnostic and **are not mixed with HLLC**. Their 90-step
seconds per step were about 0.395 and 0.391, respectively. HLLC allocation
jobs began at `1955618.sqd` (1 node), followed by `1955619`–`1955624.sqd`
(2, 4, 8, 16, 32, 64 nodes). Check current scheduler states before using
those IDs. The intervening HLL 4–64-node queued jobs `1955613`–`1955617`
were cancelled before running.

The paper by Kolb et al. (2013, A&A 559 A80, §4.6.4) reports that HD
accounts for 40–50% of the total HD+FLD runtime on its 1024×64×256
accretion disk *strong-scaling* test (64–1024 cores, old Xeon E5440 and
PETSc). This is problem-dependent; it corresponds to a total/HD cost ratio
of 2–2.5 in that test. Our PLUTO HD-only weak scaling can compare measured
HD efficiency and per-rank throughput with Athena++ on SQUID. It cannot
measure PLUTO's FLD/HD ratio or numerically confirm that literature ratio.
