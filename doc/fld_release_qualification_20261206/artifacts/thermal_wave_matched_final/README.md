# Paper-ready 3D thermal wave on the final source

Execution commit `f1c87418610f01895b12a520e75be204ae638193`, `src/`
tree `6c12005803535e0e57a4dd1e751db847fed7482f`, binary SHA-256
`17fa62ccd2d26f1c9aadd05a91a0413897f4a33b1f7b4e10cd29c5f1159498b6`.
The binary was reused from the separately verified exact-source run; its
isolated build and full configuration remain under the local raw directory.

Both high-resolution runs use the same physical input as the 2026-12-05
paper diagnostic: `init_time=1e-6 s`, elapsed time `1e-7 s`,
`sigma_r_floor=0.01 cm^-1`, Planck opacity `1e6 cm^-1`, 5-point
cell-average initialization, and finest spacing `6.25 cm`. The final
source uses the supported conservative common-face AMR operator. The input
diff versus the old paper diagnostic is limited to job name, output-log
interval, and an omitted debug toggle whose default is false; physical
settings are unchanged.

| Case | 10 K shell front | Cell-average similarity shell front | Contrast L1 | Strict Newton | Relative energy drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform 64 | 60.75429256 cm | 61.22006752 cm | 0.003402653 | 101/101 | +4.97e-15 |
| AMR root 32 + 1 level | 60.75429256 cm | 61.22006752 cm | 0.003402653 | 101/101 | -2.24e-15 |

Mass drift is zero in both runs. Uniform has 512 level-0 MeshBlocks; AMR
has 56 coarse and 64 refined blocks. Their final saved temperatures agree
after restriction on all 61,440 AMR leaf cells, including the 1,536 coarse
cells touching refinement. The old paper diagnostic and this final-source
run have exactly equal initial HDF arrays. Uniform final arrays are also
exactly equal. The AMR final `user_out_var` differs only at floating
roundoff, maximum absolute difference `1.923e-16`; the remaining datasets
are equal. See [the archive comparison](../../thermal_paper_archive_comparison.json)
and [its script](../../compare_thermal_paper_archive.py).

The **continuous pointwise** 10 K similarity front is 55.48039 cm. It
cannot be compared directly with the shell-interpolated numerical front:
cell projection and radial shell averaging move the *reference* 10 K
crossing to 61.22007 cm. The 7-point tensor-quadrature reference and
the cell-mean contrast L1 used above are reproduced by
[the standalone analysis](../../analyze_thermal_matched.py). Initial
contrast L1 is 0.000826705; final L1 is 0.003402653. The final numerical
shell front is 0.46577 cm inside the projected reference. These values
exactly reproduce the earlier paper diagnostic metrics, now with the
conservative AMR path enabled in the final source.

Reproduce from the source repository root:

```sh
python3 tst/nrfld_validation/run_thermal_wave_matrix.py \
  --preset fast --mpi-ranks 4 --build-jobs 8 \
  --analytic-init-cell-average --output-root OUTPUT_DIR --run-name matched
python3 doc/fld_release_qualification_20261206/analyze_thermal_matched.py \
  OUTPUT_DIR/matched ANALYSIS_DIR
```

The analysis can also run directly against this archived directory in place
of `OUTPUT_DIR/matched`; its high-resolution full 3D fields and exact inputs
are included here.

This archive includes all four inputs and solver logs, high-resolution
initial/final full 3D HDF fields, high-resolution histories, radial CSVs,
figure previews, summaries and SHA-256 receipts. The raw complete outputs
remain at `/home/kosuke/simulation/fld_release_thermal_matched_src6c_20261206/matched/`.
