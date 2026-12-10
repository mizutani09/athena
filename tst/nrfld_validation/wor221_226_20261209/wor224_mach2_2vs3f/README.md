# WOR-224: Mach 2 `xorder=2` versus `3f`

This comparison uses the fixed publication Mach 2 shock input and an isolated
Athena++ master reconstruction overlay. The production FLD solver and paper
TeX were not changed. The `3f` N256/N512 completed outputs are reused from
`../wor224_mach2_3f/`; the `2` N256/N512 controls are newly run using the
**same** optimized binary, SHA-256
`938c094c41b3de07216aace0a6a285b6f6e7d4a52170775b242ff5e9ad2c90c2`.
The overlay `src` tree is `e422a2b834c3f7b4c62900a2f9540a0d41bf6350`;
the publication baseline is commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`,
`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`.

The input pairs differ only in `time/xorder` and the output `problem_id`.
They use RK2, N256 or N512 x 8 x 8 cubic cells, identical initial/boundary
conditions and FLD settings, and reach `t=0.05 s`. The independent steady
Mach 2 BVP and alignment/error definitions are described in
`../wor224_mach2_3f/README.md`. `analyze.py` audits the four runs and writes
metrics and full profile CSVs under `results/`.

The editable `../wor224_mach2_3f/plot_mach2_paper_style.py` accepts
`--first-order 2 --results-dir <results-directory>`. It uses the exact plotting
routine of the earlier `3` versus `3f` figure. A regression run with
`--first-order 3` reproduced the prior full-range and local-zoom PDFs with
identical SHA-256, verifying that the new comparison retains the same layout,
fonts, line widths, markers, axes, and ranges.

Run after all four HDF/log sets are available:

```bash
python3 tst/nrfld_validation/wor221_226_20261209/wor224_mach2_2vs3f/analyze.py
python3 tst/nrfld_validation/wor221_226_20261209/wor224_mach2_3f/plot_mach2_paper_style.py \
  --first-order 2 \
  --results-dir tst/nrfld_validation/wor221_226_20261209/wor224_mach2_2vs3f/results
```

The early figure in `preview_archived_n512/` uses the fresh same-binary N256
PLM result, the archived fixed-source N512 PLM result, and the completed `3f`
profiles. It is explicitly provisional. The final same-binary N512 control is
kept separately under
`/home/kosuke/simulation/wor224_mach2_2vs3f_runs_20261210/`.

## Final same-binary results

The final N512 `xorder=2` run completed at `t=0.05 s` in 20,304 cycles.
The matched `3f` run used the same binary and cycle count. Both resolutions
have positive density, gas temperature, and radiation energy. The largest
final Newton max-norm residual is below `3.5e-15`; the largest true FGMRES
relative residual is below `3.4e-9`. No backup event occurred. The shock
position stopped moving over the final interval measured by the analyzer;
the remaining profile drift is reported in the metrics CSV.

| Resolution | Peak gas temperature, 2 [K] | Peak gas temperature, 3f [K] | Local BVP L1, 2 | Local BVP L1, 3f | L1 reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| N256 | 222.978463 | 219.939529 | 0.008154571 | 0.007819554 | 4.11% |
| N512 | 221.706369 | 220.086910 | 0.004476487 | 0.004144762 | 7.41% |

The `3f` peak is lower by 3.039 K at N256 and 1.619 K at N512.
The independent steady BVP has a peak of about 220.415 K. The reduction in
local gas-temperature error does not imply a monotone improvement in every
field: the wide radiation-energy BVP L1 is lower with 2 at N512
(`0.00536141` versus `0.00553496`). Thus the claim is restricted to the
reported gas-temperature metric and shock-spike behavior.

The main manuscript-style plot is
`results/wor224_mach2_2_vs_3f_paper_style.pdf`, with a separate local zoom.
The full numerical values and hashes are in
`results/wor224_mach2_2_vs_3f_metrics.csv` and
`results/wor224_mach2_2_vs_3f_paired_differences.csv`.
