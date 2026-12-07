# Full-node MHD versus MHD+FLD cost on XD2000 (WOR-201/WOR-187)

## Provenance and method

Fixed merge commit: `54494e9ee31c8abf87e2a7b9429748516383dd5d`;
`HEAD:src`: `62db17d416cd7f2e733b134d95f939a7c33746cf`.
No solver source, default, or algorithm was changed. The material-EoS
executables reuse the accepted WOR-201 PGen-only overlay from `bb908fa7`.
The solver source in both material builds is the fixed tree. The old 1/8-rank
control remains in `../analysis/table1_table_runs.csv` and
`../analysis/table1_table_summary.json`; the already completed ideal-gas
full-node results are reused from `../analysis/figure11_runs.csv`.

All runs used XD2000, one MPI rank per physical core, `--cpu-bind=cores`,
`--hint=nomultithread`, `OMP_NUM_THREADS=1`, 112 ranks per active node and
64³ cells per rank. One active node occupied one of two exclusively reserved
M-test-a nodes; the 20-node job reserved and used 20 nodes. The per-job
`placement.txt`, Slurm record, module list and input/binary/asset hashes are
in the raw archives. Builds used Intel oneAPI compiler 2025.1.1, Intel MPI
2021.15, double-precision HDF5 and `-O3 -ipo -xhost`. The material-EoS
executables both used `-qno-openmp-simd`; the ordinary ideal-gas executables
both used `-qopenmp-simd`.

Within each EoS workload, MHD and MHD+FLD start from matched gas and magnetic
fields and use the same EOS, domain, MPI decomposition, timestep, compiler
options and timing window. FLD adds its radiation field and opacity. The
ideal-gas run uses constant opacity, `dt=1e-4`, and 30 measured steps after
one warm-up step. The material-EoS run uses the Tomida material table and
Semenov opacity table, `dt=1e-5`, and 15 measured steps after one warm-up
step. Both use a periodic, tiled, smooth 3D state, but the material PGen
perturbs temperature while the ideal PGen perturbs pressure. The material
workload also differs in EOS lookup cost and initial thermodynamic state.
Thus, ratios are comparisons *within* each workload; their difference is
not an isolated EOS effect.

Each repeat is a separate MPI process launch. The elapsed time per step is
the largest per-rank wall window divided by the measured step count. Peak RSS
is the maximum `/usr/bin/time` value over all ranks and repeats. Initialization,
warm-up and HDF5 output are outside the measured window. The analysis rejects
incomplete runs, missing rank records, wrong cells or timestep, failed Newton
convergence and true FGMRES residuals above the unchanged `1e-8` target.
All 12 new material runs passed. No backup or special linear acceptance was
recorded. The largest material true linear relative residual was `9.935e-9`;
the largest final nonlinear maximum residual was `6.266e-11`.

## Paper Table 1 data

Times are three-run medians; parentheses show observed min–max. Cost ratio
is the quotient of the two time medians. RSS is peak MiB per MPI rank across
the three repeats. The CSV/JSON contain paired ratio ranges and solver shares.

| EoS and opacity | Nodes | Ranks | MHD s/step | MHD+FLD s/step | Ratio | Peak RSS MHD / FLD MiB/rank | FLD solve share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ideal, constant | 1 | 112 | 0.1689 (0.1679–0.1719) | 1.1854 (1.1573–1.2671) | 7.02 | 514 / 1019 | 58.8% |
| Ideal, constant | 20 | 2240 | 0.1779 (0.1775–0.1789) | 1.3051 (1.2923–1.3283) | 7.34 | 560 / 1079 | 60.0% |
| Material, table | 1 | 112 | 0.6682 (0.6507–0.8220) | 2.1115 (2.0930–2.4506) | 3.16 | 432 / 917 | 44.0% |
| Material, table | 20 | 2240 | 0.8779 (0.8496–0.8982) | 2.5770 (2.3550–2.5876) | 2.94 | 476 / 974 | 48.9% |

The material 1-node samples have appreciable wall-time scatter although
their solver work and convergence are identical: each FLD repeat has 15
Newton iterations and 161 FGMRES iterations, while each 20-node repeat has
15 and 151. The three measured 1-node paired cost ratios span 2.57–3.67;
the 20-node paired ratios span 2.77–2.94. The range is reported rather than
discarding a valid sample. The 1-node pilot, job 357737, reached convergence
with 0.32/0.82 GiB peak RSS for MHD/FLD, giving room under the 115 GiB/node
limit before production runs. The production jobs were 357741 (1 active node)
and 357742 (20 nodes).

The measured intervals advance `1.5e-4` code-time units for the material
pair. The corresponding median measured-window wall times are 10.02 versus
31.67 s (1 node), and 13.17 versus 38.65 s (20 nodes). The ideal-gas
measured intervals advance `3.0e-3` code-time units and are reused from
WOR-187. The different physical intervals must not be directly compared
between EoS workloads.

## Publication wording

> Using 112 MPI ranks per XD2000 node and 64³ cells per rank, the median
> MHD+FLD/MHD timestep-cost ratio was 7.02 on one node and 7.34 on 20 nodes
> for the ideal-gas, constant-opacity benchmark. For a separate matched
> material-EOS, tabulated-opacity benchmark, the corresponding ratios were
> 3.16 and 2.94. Each value is based on three independent launches with one
> warm-up step removed. The implicit FLD solve accounted for 59–60% and
> 44–49% of the measured MHD+FLD wall time, respectively. The benchmarks
> differ in thermodynamic state and timestep, so the difference between
> their ratios cannot be assigned to the EOS alone.

## Reproduce and audit

The exact submission file is `run_fullnode_table.sbatch`; the initial
resource check is `pilot_fullnode_table.sbatch`. The 1-node command used
`sbatch --nodes=2 --ntasks=224 run_fullnode_table.sbatch 1` and the
20-node command used `sbatch --nodes=20 --ntasks=2240
run_fullnode_table.sbatch 20`. The first command runs 112 ranks on one of
the reserved nodes. The raw archives are `raw/table_n1_357741.tar.gz`
(SHA-256 `147931be94864e3479e8006acaa66ad6a11a0c4aeea8136a1bf4d47cb5d4c7d1`)
and `raw/table_n20_357742.tar.gz` (SHA-256
`d15f2754ef103aeb2f27a2d9eaf34bb003dccec62fffe7fd8a868b2f12b71100`).
Each includes Slurm metadata, placement, per-rank performance/RSS records,
stdout/stderr, module list and SHA-256 inventory. Run the audit with:

```bash
python3 table_fullnode_20261207/analyze_fullnode_table.py \
  table_fullnode_20261207/raw table_fullnode_20261207/analysis \
  analysis/figure11_runs.csv
```

The result files are `analysis/table_fullnode_runs.csv`,
`analysis/table1_fullnode.csv` and `analysis/table1_fullnode.json`.
