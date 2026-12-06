# WOR-201 table-EOS benchmark PGen overlay

The user requested that the prior branch's material-EOS and opacity-table
benchmark PGen be brought into the final-source cost comparison. The fixed
worktree and its committed `src` tree are unchanged. XD builds copy the
fixed source into separate per-variant build directories and add **only**
`src/pgen/nrfld_performance_table.cpp` there. A recursive source comparison,
excluding that one added file, is recorded in the build job and must be empty.
The binaries are explicitly labeled *final solver plus historical benchmark
PGen*, not exact binaries of the original `src` tree.

| Component | Identity |
| :--- | :--- |
| Fixed solver and code base | commit `c1601bde19c4589ff4ab406f324e75686f24ef56`, `src` tree `6c12005803535e0e57a4dd1e751db847fed7482f` |
| PGen source | commit `bb908fa7a94ba041e71872a27f9c908456725c77` on `codex/wor201-matched-cost-20261204` |
| PGen SHA-256 | `7069126c12b0999390fc9618dc2a3e65d6a8de498aa355834eaf54f3e2ae5c75` |
| Original input SHA-256 | `af1efd89f9beb15642d016603050486dd452bdbe21fe5e36864db19d85698d5a` |
| Tomida material EOS SHA-256 | `742a3456923d4c7056c3705accbcc793af3e0c79408a2f597a0cd9271b13ba43` |
| Semenov opacity SHA-256 | `6c42445452bca6aeca1253f31ab049b2ff107dea3601f946b4c61c93db022f94` |

The same table asset hashes are present locally under
`/home/kosuke/simulation/test/rad_nr/wor92_20261107/bundle/data/` and on
XD under `/work/mizutaniks/wor183/paper64_build/source_nr/data/`. The job
records the absolute XD paths and hashes used at runtime.

The archived PGen and input in `legacy_wor201_reference/` are byte-identical
to the files at that commit. The old benchmark job was 355130; its 1- and
8-rank median ratios were 6.275 and 5.801 with `dt=1e-5`. The new run
retains the old PGen, input, table assets, fixed timestep, 1/8-rank
placement and 15 timed steps after one warm-up step, but uses the final
solver source and an exclusive M-test-a production allocation.

The first overlay build attempt (XD job 356911) used the normal
`-qopenmp-simd` release flag and failed at compile time in
`src/eos/general/general_mhd.cpp`: its table-EOS error path contains a
`throw` inside an OpenMP SIMD region. This is a preexisting compiler/source
incompatibility, not a solver convergence failure. The retry (job 356912)
uses the old table benchmark's `-qno-openmp-simd` for **both** MHD and
MHD+FLD builds. `-O3`, `-ipo` and `-xhost` remain enabled. No source or
algorithm change is made to work around the compile error. This build flag
must be reported because the ideal-gas control used `-qopenmp-simd` and is
not a direct cost-ratio comparator.

Production measurements and numerical validation appear below. The complete
build and run logs are under
`/work/mizutaniks/fld_final_perf_20261206/table_overlay/` on XD2000.

## One-rank pilot, job 356912

Both builds completed four cycles with `dt=1e-5`. The three post-warm-up
MHD+FLD steps each converged in one Newton iteration with true FGMRES
residuals below `1e-8` (largest `7.41e-9`); no backup or special linear
acceptance occurred. Peak RSS was 703 MiB for MHD+FLD and 293 MiB for
MHD. The two build copies' `src/` inventories match the frozen source
exactly before configuration when the added PGen is excluded. After
configuration, only the generated `src/defs.hpp` also appears. Pilot binary
SHA-256 values are
MHD `4d2665b4b420de6c4ce02898452fbac32b6f93186a022d342178d500db0989b5`
and MHD+FLD
`3cc6a87381c4fea80d422b342219c02d6422998fb6818398ebd0ae7f09db457a`.

The initial saved primitive fluid arrays and centered magnetic fields in
the one-rank MHD and MHD+FLD pilots are bitwise identical. Radiation energy
is finite and positive in every cell. The comparison is in
`table_overlay_initial_state_validation.json`. Pilot elapsed times include
initialization and output and are not paper timing values.
The three measured pilot steps gave 1.310 s/step for MHD and 7.661 s/step
for MHD+FLD (ratio 5.85); this is a convergence and setup check only.

## Exclusive-node matched production, job 356917

The M-test-a job reserved two exclusive nodes due to the partition minimum
and placed all active ranks on one node for both physics variants. It
completed in 5 min 32 s. Each of 1 and 8 ranks was measured in three
independent 15-step windows after one warm-up step at `dt=1e-5`. Both
variants used the same allocation, compiler, build flags, CPU core binding,
MPI placement, fluid state and table assets. All 12 runs passed validation.

| Ranks | MHD median s/step | MHD+FLD median s/step | Ratio | Peak RSS/rank MHD→FLD | Implicit solve share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.436885 | 2.525780 | 5.781 | 296.0→705.2 MiB | 67.44% |
| 8 | 0.514819 | 2.728410 | 5.300 | 367.6→775.4 MiB | 68.42% |

The physical time is `1.5e-4` for every run. Each FLD run completed 15
Newton updates and 93/94 FGMRES iterations at 1/8 ranks. Maximum true
linear residuals are `9.98e-9`/`9.71e-9`, maximum nonlinear residuals
`1.80e-11`/`1.89e-11`, with zero backup and zero special linear accepts.
The measured-window CSV, summary JSON, run manifest and raw archive are
`table1_table_runs.csv`, `table1_table_summary.json`, `run_manifest.json`,
and `raw_matched_table_356917.tar.gz` (SHA-256
`9a2a2315f24b60263ea9cdfc8a04355e5dfc76276a413f12cd4c1466f32558a7`).
