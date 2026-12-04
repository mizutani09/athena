# WOR-187 source and figure handoff, 30 November 2026

## Decision supported by completed measurements

The selected **table-free periodic sample** uses the elongated
7×4×(4,20,40,80) MeshBlock grids, FMG predictor with FGMRES fallback,
fixed MG 2+2 smoothing, and FGMRES inner tolerance `1e-5`. Its unchanged
nonlinear true-residual gate is `1e-8`. The 20-node full-volume field,
conservation, and 1/20-node checkpoint-restart screens passed. This
decision applies to the frozen sample binary and input only. It does not
select `1e-5` for protostellar collapse or convection: three-repeat
five-node A/B timings found no improvement in either application. Keep
their established strict tolerances (`2e-8` and `1e-8`, respectively).

The matched-layout HD/MHD/FLD figure and caption are in
`wor183_paper_scaling_draft_20261129/`. It compares three independent
30-cycle runs per point on M-test-a, with cycle 1 excluded. At 20 nodes
the weak efficiencies are 94.14%, 96.51%, and 80.78%; FLD costs
13.38× HD and 5.37× MHD per step on this sample. The FLD 90% weak
efficiency and HD-relative 3–4× cost targets remain unmet. These
numbers are measurements of the frozen binaries, not yet of a Git-tagged
publication source. No claim of a general 3-D application speedup is
supported by the transfer check.

## Exact XD2000 artifacts

All paths below have prefix `/work/mizutaniks/wor183/` except the
application restart seeds referenced by the job scripts.

| Case | Frozen source snapshot | Source manifest SHA-256 | Executable | Executable SHA-256 |
| --- | --- | --- | --- | --- |
| Table-free sample | `five_x_hydro_diffusion_20261128/` | `29e8733eeca8bde1155d568ab616562ff984f03382c158b343687b08aaa324fa` | `five_x_hydro_diffusion_20261128/athena_fld_hydro_diffusion` | `fab561f42c418c3b2c04778f97d4c5e67468bbbd616d2fce211a1eec510b4d75` |
| Collapse transfer | `source_collapse_mgfast_min5/` | `30415714ecbc04d9c139bd462c9374ac3d9dcb2639bf565add2e326855aa5a66` | `source_collapse_mgfast_min5/bin/athena` | `68507e8d296ceaad3a75fee6a8489d11dd3519ff8f79a1bec465c2ddc2bcd20d` |
| Convection transfer | `source_convection_mgfast_min5/` | `3497648851cab3bf4fcb0641c6ab6c0eaf3798a5e8ace027e54d8367cf896856` | `source_convection_mgfast_min5/bin/athena` | `869798ac31feaa032c5692884d5df58e834e97f02cd9ae95d057b1c7509d7a5e` |

The sample input is
`five_x_build_20261128_v1/inputs/radiation/athinput.nrfld_performance_ideal_64`
with SHA-256 `d5b0c6ddbec5317457f1cf6c566147a524a125216724d11ad19b9e1f23e73643`.
`run_wor187_sample_field20_20261129.sbatch` records the command-line
overrides used for the field gate; the scaling scripts and raw CSV are
listed in the figure package. The sample was built with `icpx`/`mpiicpx`
at `-O3 -ipo -xhost -qopenmp-simd`, double HDF5, and MPI. The two
application sources are separate builds with table EOS/opacity and
their own restart seeds, environment flags, and MPI runtimes; the exact
commands are in `run_wor187_application_gate_20261129.sbatch` and
the two timing scripts. Do not combine the three executable hashes into
a single implied production source.

The matched-figure job 351335 invoked the HD and MHD binaries copied
to `five_x_hydro_diffusion_20261128/athena_hd` and `athena_mhd`.
Those copies are byte-identical to
`five_x_build_20261128_v1/athena_hd` and `athena_mhd`, with SHA-256
`069bc0e361d4a559a899ab8b64bea88103d893f8d2a443a5502acf8587d89b9d`
and `67a28a4e133ca7cee4d0f922abd3f6b4313761cbaf257f6c87e58c06a6c7b79e`.
Their common XD source tree's `src/` manifest is
`wor187_results_20261129/xd_hdmhd_source_sha256_manifest.txt` with
SHA-256 `f061f18db757661094683ade5dc60af10a7bb50bb2f7158c979398bf65abf5bb`.
The same tree was configured separately for HD (HLLC, magnetic field
off) and MHD (HLLD, magnetic field on), both with adiabatic EOS,
FLD off, MPI, double HDF5, and `icpx`/`mpiicpx` with
`-O3 -ipo -xhost -qopenmp-simd`. The live `defs.hpp` in that shared
build tree reflects its last configured build; it is generated anew
for HD and MHD and is not a common binary configuration file.
The exact measurement submission script is
`run_wor183_sample_hdmhd_20261129.sbatch` (SHA-256
`cd9542585a982eef49dde66bc95aa4589f80f07dffc37fb8942f032d815fabe5`).

The sample source chain is documented by
`run_wor183_five_x_build_xd.sbatch` and
`run_wor183_hydro_diffusion_build_xd.sbatch`: copy the aggressive MG
source to `five_x_build_20261128_v1`, stage the sample pgen/input and
FLD source, then copy that tree and apply the hydro closure and
diffusion-only preparation scripts before rebuilding. Those build
directories have no `.git`. The convection snapshot has Git HEAD
`1924314e611eca8e89e451860032e4363dd0f9e3` but had 31 dirty
entries when inspected; that commit alone is not the tested source.
The collapse snapshot has no `.git`.

The two 3-D transfer scripts use fixed restart seeds and table-data
links. Their small external table assets were hashed on XD:

| Case | Asset in the run's `data/` tree | SHA-256 |
| --- | --- | --- |
| Collapse | `eos/protostellar_tomida2015_material.tab` | `742a3456923d4c7056c3705accbcc793af3e0c79408a2f597a0cd9271b13ba43` |
| Collapse | `opacity/protostellar_semenov2003_nrm_c_a.h5` | `6c42445452bca6aeca1253f31ab049b2ff107dea3601f946b4c61c93db022f94` |
| Convection | `AthenaNataEosTable_solar_deep.tab` | `981b6dad13d1ceb55352088dd15797bfa73d6a12408e3503c5c538a395c938fe` |
| Convection | `opacity_table_rhoT_3p0_6p3.h5` | `cc5912dd3896c39c1ea3fde0d315dc16c136303a8c363ab58fa56b705b909aaf` |

The collapse data entries are symlinks to the frozen WOR-124 source;
the convection data are under `/work/mizutaniks/wor91/data/`.
The application restart seeds are 956,018,838 and 1,179,752,599 bytes,
respectively. Their paths are fixed in the job scripts; SHA-256 of
these large restart files remains to be recorded by WOR-114 before a
fully portable application manifest is claimed.

The five small stage/preparation files were copied byte-for-byte from
XD to `wor187_replay_assets_20261130/` and their SHA-256 checksums
verified after transfer. This preserves the two transformation scripts,
sample pgen, sample input, and staged `fld.cpp`. It is **not** a complete
source snapshot by itself: the aggressive MG base and all three final
`src/` trees remain at the XD paths above. The sample tree is also
reconstructable locally from the delta archive described next.

For the sample alone, a 25-file delta archive relative to Git HEAD
`e0930e3` was also retrieved as
`wor187_results_20261129/sample_src_delta_to_e0930e3.tgz`
(SHA-256 `0064cf5356847d6de433377c52250c98e6b8659a3013a81d8dbce181d4469d20`).
It was applied to the isolated worktree
`/home/kosuke/simulation/athena-wor187-sample-replay`, branch
`codex/wor187-sample-replay-20261130`. All **428 of 428** `src/` files
in that worktree match the XD sample manifest byte-for-byte, and the
worktree contains exactly 428 `src/` files. The worktree is deliberately
uncommitted and has not been used for performance claims.
Its source modifications need review before they become a publication
commit; the main dirty checkout was not changed by this replay.
The review-oriented diff against `e0930e3` is
`wor187_results_20261129/sample_replay_e0930e3.patch`
(SHA-256 `4adb3cfc5c7cc56fe8e692188df5b66732e3cfad780d8bf3e967464e06be5350`,
4000 lines). The patch excludes ignored/generated `src/defs.hpp` and
three ignored Fortran/pgen files; use the 25-file archive and full
manifest when exact snapshot reconstruction is required. `git apply
--reverse --check` succeeds against the replay worktree.
A separate temporary copy of the exact replay configured and built
successfully with local `g++`/`mpicxx`, MPI, FLD, and double-precision
HDF5. Its executable SHA-256 is
`cf4ade63235944997d6202ba847f18b7325af6d435fcf67f90dacd50478abc95`.
The temporary build directory is recorded in
`wor187_results_20261129/local_replay_build_path.txt`. This is a
compile smoke check on a different compiler and machine; it is not a
numerical gate or a reproduced XD2000 timing result. An XD-matched
clean rebuild and representative regression remain for WOR-188/114.

The same replay procedure has now reconstructed the two application
source trees in separate worktrees:

| Case | Replay branch/worktree | XD-to-HEAD delta archive SHA-256 | Verified source files | Review patch SHA-256 |
| --- | --- | --- | ---: | --- |
| Collapse | `codex/wor187-collapse-replay-20261130`, `/home/kosuke/simulation/athena-wor187-collapse-replay` | `575e755787b37a8f84cc0fc2e52738a448546b5eb1787316aa6b9387407b781a` | 431/431 | `92082138c93d38c8e5f8b5da9f864a82be21be59cdcf716d6a4f2ab2836b5ba8` |
| Convection | `codex/wor187-convection-replay-20261130`, `/home/kosuke/simulation/athena-wor187-convection-replay` | `20c20701f7cd6b6fad1daea0f4ae85ba512d13afeaebdf00e65ce35c268323a3` | 430/430 | `f3cf4389bedf05adf1292dfa48177c079ad05e0a5580e7881d55c194015453e4` |

The archives and patches are in `wor187_results_20261129/`. All three
source inventories match their XD snapshots exactly. The collapse
replay configured and built successfully with local GCC/MPI and has
executable SHA-256
`166079c1bdd18ffb37a0421e58f4a4b19e90b7bb5b71174f53d2b3ddbfdc4c1d`.
The convection replay also configured and built with local GCC/MPI,
and has executable SHA-256
`0f09f78be2377592cc5f19b2ea79e07b0e77193633219f58d52d13c3d9b09b2a`.
Both local configurations report their intended table EOS, pgen, FLD,
MPI, and single-precision HDF5; collapse additionally reports MHD and
multigrid self-gravity. These compile smoke checks do not verify table
assets or numerical evolution.
Review patches exclude
generated `defs.hpp` and `.orig` backup files. The archives preserve
those files for exact bytewise reconstruction. No replay worktree has
been committed, pushed, or merged.

The HD/MHD source was also reconstructed byte-for-byte in isolated
worktree `/home/kosuke/simulation/athena-wor187-hdmhd-replay` on branch
`codex/wor187-hdmhd-replay-20261130`. It differs from the sample
snapshot in only four of 428 `src/` files: generated `defs.hpp`,
`fld.hpp`, `calculate_radiation_face_states.cpp`, and `NRFLD.cpp`.
The four-file delta archive `hdmhd_delta_from_sample.tgz` has SHA-256
`3792c9bfbb5a2dddeabf1f81abc9a1de9ece9aa73d6a3ce4d5d5583130bf12d7`;
the review patch `hdmhd_replay_e0930e3.patch` has SHA-256
`378bf11c608768d60f86fb699452b37931e3c3976c97bd595244bb6bd4cacd20`.
All 428/428 files in the reconstructed tree match the XD source
manifest. A separate local GCC/MPI copy configured and compiled both
HD (HLLC) and MHD (HLLD) with the expected adiabatic EOS and double
HDF5; executable SHA-256 values are
`d25d84ddf5c2fb9656b6c9577075ec2a90681ea35eb1ed1616cca08825a9a253`
and `986754b4e89d7c9c6f68850bc13e99ed2989ede4383936631ad7200effbb42e2`.
The temporary path is in
`wor187_results_20261129/local_hdmhd_build_path.txt`. This completes
file-level source provenance for every plotted physics build; commit
review remains. XD clean-rebuild job **351606 completed with exit 0**
and produced HD/MHD binaries with SHA-256
`f619765e74b56ed481c12d5e09448de5af2bf537d9d2d8d00eac2ae3cfc09bfe`
and `d373ef96d822667887922bdfaafab4fbb891d65db64ec68c7189447439e6862d`.
Like the FLD rebuild, their binary bytes differ from the original
builds. The 112-rank three-cycle pair job 351607 completed with exit 0.
Its first comparison job 351608 failed only because the comparator
assumed one HDF5 dataset per file, while MHD has separate `prim` and
`B` datasets. After extending the blockwise comparator to honor
`DatasetNames` and `NumVariables`, job **351613 completed with exit 0**.
At identical physical time across all 112 MeshBlocks, all five HD
primitive fields, all five MHD primitive fields, all three MHD
cell-centered magnetic fields, and every final history column match
the original binaries **exactly**; no nonfinite cells occur. The raw
report is `wor187_results_20261129/hdmhd_rebuild_pair_351613.json`.
Thus all three plotted physics binaries have bytewise-reconstructed
source and a short XD clean-rebuild numerical replay. The matched
figure still needs a reviewed publication commit/patch mapping before
it is treated as a production-source measurement.

To reconstruct a source tree without touching an existing dirty
checkout, create a new worktree at commit
`e0930e309d62f01df6a78bb51e5b9558b7b0ccc7`, then extract the
case's `*_src_delta_to_e0930e3.tgz` into that worktree. Check every
`src/` SHA-256 against `xd_source_sha256_manifest.txt`. For a
reviewable patch, use the corresponding `*_replay_e0930e3.patch`;
those patches intentionally omit ignored generated/backup files.

## XD2000 sample clean rebuild and numerical replay

The first isolated clean-rebuild job 351592 compiled and linked the
sample but failed when invoking the MPI executable directly for `-c`
outside `srun` (`PMI2_Job_GetId returned 14`). The corrected script
uses `srun --mpi=pmi2` and `I_MPI_PMI_LIBRARY=/lib64/libpmi2.so`.
Job **351595 completed with exit 0** in 1m29s. Its 428-file source
manifest matches the frozen source before and after configuration and
build. The configuration reports the same sample pgen, adiabatic EOS,
FLD, MPI, double HDF5, and `icpx` as the measured binary. The clean
build loaded `PrgEnv-oneapi/2025.1`, `compiler/2025.1.1`,
`mpi/2021.15`, and `hdf5-parallel/1.14.5`; the compiler reports
Intel oneAPI DPC++/C++ 2025.1.1. The clean
rebuild's executable SHA-256 is
`bdc85ffe65da7e28415390cd02cd32a9d855b0cf92a17d341fab481ff35f942d`,
different from the measured binary's SHA-256. File-identical source
and matching configuration have therefore **not** produced a
byte-identical executable; do not use binary hash equality as the sole
numerical reproducibility test. No source tree or measured binary was
modified by these jobs.

The same-input 112-rank, three-cycle original/rebuilt pair (job 351596)
and full-volume comparator (351597) both completed with exit 0.
Physical times, all primitive and `uov` fields in all 112 MeshBlocks,
and all saved final history columns are **exactly equal**; no nonfinite
cells occurred. The raw result is
`wor187_results_20261129/sample_rebuild_pair_351597.json`.
This establishes short numerical replay for the clean build, not the
full 30-cycle or 20-node performance reproduction. Three-repeat,
output-suppressed 30-cycle timings for original/rebuilt binaries were
submitted on M-test-a as jobs 351599 (one node) and 351600 (20 nodes).
Job 351599 completed with exit 0: original/rebuilt median step times
are `0.791527`/`0.754151` s, with observed ranges
`0.778230–0.823854`/`0.736299–0.804199` s. The ranges overlap.
Every trial has 59 Newton iterations and the same maximum true
nonlinear residual `4.33973e-11`. Job 351600 also completed with exit 0:
original/rebuilt median step times are `0.945859`/`0.968458` s, with
ranges `0.926929–1.019593`/`0.926832–1.028929` s. Both variants again
have 59 Newton iterations and the same maximum true nonlinear residual
`4.81513e-11`. Both node counts show overlapping timing ranges.
The paired original/rebuilt medians differ by −4.72% at one node and
+2.39% at 20 nodes. Their one-to-20 weak efficiencies computed from
these new batches are 83.68%/77.87%, versus 80.78% in the original
matched-physics figure campaign. These differences show repeat/binary
variation; the figure continues to plot its frozen, contemporaneous
HD/MHD/FLD data rather than substituting the replay timings. Even the
optimistic within-batch max-one-node/min-20-node ratios are below 90%
(88.9% original, 86.8% rebuilt). Thus the unmet 90% target is robust
to this replay. Raw three-repeat summaries are
`wor187_results_20261129/sample_rebuild_timing_n1_351599.json` and
`sample_rebuild_timing_n20_351600.json`. These timings compare builds
of the same source, not a new solver change.

## File-level comparison with the current checkout

`wor187_results_20261129/xd_source_sha256_manifest.txt` contains a
sorted SHA-256 entry for every `src/` file in each XD snapshot. The
manifest hashes in the table above were recomputed from this file and
match the independently recorded hashes. Run
`summarize_wor187_source_provenance.py` against the manifest to recreate
`wor187_results_20261129/xd_source_vs_local_git.csv` and its JSON
summary. At local Git HEAD `e0930e309d62f01df6a78bb51e5b9558b7b0ccc7`:

| Snapshot | Files | Equal to current working file | Equal to Git HEAD file |
| --- | ---: | ---: | ---: |
| Sample | 428 | 405 | 403 |
| Collapse | 431 | 371 | 380 |
| Convection | 430 | 385 | 396 |

These counts are exact bytewise SHA-256 matches, not functional
equivalence. The `src/` inventories include generated `defs.hpp` and,
for application snapshots, `.orig` backup files that must not enter a
publication patch. Sample mismatches include the MG solver, NR-FLD,
FLD face states, and the sample pgen. The current checkout also contains
substantial unrelated dirty work. No tested source can therefore be
identified with the current HEAD or working tree as a whole, and a
fresh local build cannot be assumed to reproduce the plotted timing.
Across the three XD snapshots, 423 paths are common and only 376 of
those have identical bytes in all three. The sample differs from the
collapse source in 46 common files and from the convection source in
32; collapse and convection differ in 41. These differences include
the MG, NR-FLD, FLD closure, and Newton paths. WOR-188 must review
those paths by physics/build family instead of treating the sample
replay as a drop-in replacement for both 3-D application binaries.

## Validation and next handoff

The validation outcomes and raw comparison JSONs are in
`wor187_validation_plan_20261129.md` and
`wor187_results_20261129/`. The strongest sample checks are job
351342/351344 (strict/candidate fields) and 351515/351519 plus
351521/351522 (1/20-node restart). Application transfer timings are
351352/351353; full-volume application pilots are 351351/351349.

For WOR-188, turn the three isolated source replays into reviewed patch
series. Separate sample-specific closure/solver work from application
code, generated configuration, external tables, and backup files.
Check each reconstructed binary against the frozen executable's
configuration and run the necessary numerical and timing regressions;
matching source hashes alone does not guarantee matching binary bytes.
For WOR-114, record the resulting commit, build and input manifest,
external asset hashes, raw-run paths, and figure script in the paper
source manifest. The existing figure remains a **validated benchmark
snapshot, draft for publication source provenance** until that mapping
is complete.
