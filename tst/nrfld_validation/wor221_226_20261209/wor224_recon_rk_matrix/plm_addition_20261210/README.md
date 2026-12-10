# WOR-224: `xorder=2` added to the pulse reconstruction/RK comparison

The six-panel PDF in `results/` compares the aligned moving and static pulse
profiles for `xorder=2,3,3f,3c,wenoz`, each with RK2 and RK3. It retains the
layout and definitions of the existing eight-series figure. The gas and
radiation differences are normalized by the static pulse amplitudes; the
velocity difference is normalized by the imposed advection velocity. All
panels show the full original x range, -512 to +512 cm.

Only the missing `xorder=2`/RK3 static and moving runs were calculated anew
(XD job 361342, P-debug, eight ranks, exit 0). The `xorder=2`/RK2 pair was
reused from fixed-source XD job 359835. The other eight profiles are exact
copies of the completed `results_full/` profiles. The RK2 and RK3 physical
inputs and initial HDF states were checked for equality. The RK2 and RK3
binaries have different SHA-256 values, recorded in `results/manifest.json`;
the earlier source-control comparison found zero physical-field difference
for the fixed-source and overlay baseline RK2 runs. This cross-binary reuse
is visible in the manifest and must be considered when attributing tiny
RK2/RK3 differences. No production solver or paper TeX was changed.

| Order | RK | Gas contrast L1 | Radiation contrast L1 | max absolute velocity contrast |
| --- | --- | ---: | ---: | ---: |
| 2 | 2 | 0.001352826 | 0.001467552 | 0.003141944 |
| 2 | 3 | 0.001352726 | 0.001467496 | 0.003139937 |
| 3f | 2 | 0.000250150 | 0.000197338 | 0.004853488 |
| 3f | 3 | 0.000254324 | 0.000200354 | 0.004988380 |

For this pulse and traversal distance, 3f reduces the frame difference in
gas and radiation by about a factor of five to seven relative to PLM. RK3
changes the PLM gas and radiation L1 contrast by less than 0.01% relative to
RK2. Velocity contrast is a different observable and does not follow the same
ranking. The full ten-row metrics table is in
`results/wor224_recon_rk_matrix_metrics_with_plm.csv`.

Recreate the figure and CSVs from the archived raw runs:

```bash
python3 tst/nrfld_validation/wor221_226_20261209/wor224_recon_rk_matrix/plm_addition_20261210/analyze_and_plot.py \
  /home/kosuke/simulation/wor224_plm_rk3_runs_20261210/job361342
```

`prepare_inputs.py` regenerates the two RK3 inputs from the archived
`xorder=3`/RK3 inputs; `run_missing_rk3.sbatch` is the exact job script.
The raw outputs and logs are under
`/home/kosuke/simulation/wor224_plm_rk3_runs_20261210/job361342/`.
