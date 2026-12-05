# Final-source 3D thermal wave

Four fast-matrix cases passed on execution commit
`f1c87418610f01895b12a520e75be204ae638193`, `src/` tree
`6c12005803535e0e57a4dd1e751db847fed7482f`. Binary SHA-256:
`17fa62ccd2d26f1c9aadd05a91a0413897f4a33b1f7b4e10cd29c5f1159498b6`.

The high-resolution point-initialized control uses the same finest spacing,
`6.25 cm`: `uniform64_final` has 512 level-0 MeshBlocks; `amr32_final`
has 56 level-0 and 64 level-1 MeshBlocks. Both completed 101/101 strict
Newton solves with no relaxed acceptance. Their final `Tgas` contrast L1
error against the point-sampled similarity reference is identical,
`0.008682298089208352`. Mass drift is zero; total-energy drift is
`7.19e-15` (uniform) and `6.20e-16` (AMR). The final measured 10 K front
is `59.71844000459941 cm` in both, compared with reference
`55.4803947119707 cm`. The initial threshold already differs from the
continuous reference, as documented in the main qualification report.

This directory archives all four effective inputs and solver logs, radial
CSV profiles, comparison plots, and initial/final full 3D HDF fields for
the high-resolution pair. `SHA256SUMS` verifies the 34 archived files.
`analyze_thermal_replay.py` in the parent report compared all 92 HDF files
and 828 datasets across the predecessor and final source runs: every
numeric dataset agreed exactly, and the analysis summaries matched. Its
JSON receipt is `thermal_replay_results.json` in the parent report.

This matrix left `problem/analytic_init_cell_average` at its default false.
It checks final-source source equivalence and AMR behavior, but its reference
projection differs from the cell-average initialization and reference
required for the paper panel. The separate matched final-source receipt in
the parent report supplies that panel.

Reproduce with `python3 tst/nrfld_validation/run_thermal_wave_matrix.py
--preset fast --mpi-ranks 4 --build-jobs 8 --output-root OUTPUT_DIR
--run-name final` from the source repository root.
