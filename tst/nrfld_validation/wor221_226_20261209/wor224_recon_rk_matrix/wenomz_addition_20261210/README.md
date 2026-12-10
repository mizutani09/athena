# WOR-224 isolated WENO-MZ pulse comparison

This branch exposes the already present `WENOMZ` reconstruction functions as
`time/xorder=wenomz` and routes both hydro and explicit FLD scalar face states
through them. The WENO-MZ formula is unchanged. The publication solver and its
defaults are unchanged. The option is limited to uniform Cartesian grids,
matching the existing WENO-Z comparison guard.

`prepare_inputs.py` changes only `time/xorder` and `job/problem_id` in the
existing WENO-Z inputs, for static/moving frames and RK2/RK3. The matched
128×8×8, 8³ MeshBlock pulse uses the original end time 906.75278 code units.
The prior ten profile series are reused. The new WENO-MZ cases will be added
to the same six-panel aligned moving-minus-static figure.

The local double precision MPI pilot compiled with
`--prob=nrfld_advect_radiation_pulse -nrmgfld -hdf5 -h5double -mpi
--nghost=3 --cflag=-O3`. A 20-step static pilot reached cycle 20, had finite
outputs, converged Newton/FGMRES solves and peak RSS 109,712 KiB. Full XD
results and hashes are documented below once complete.

The four-case XD pilot is job 361395 (P-debug, 8 ranks, completed in 35 s).
All 20-step cases had positive rho, Tgas and Erad, max accepted nonlinear
residual below `2.4e-11`, and max true linear residual below `9.9e-9` against
the `1e-8` linear target. Build source commit `ab8b4fb244f2aa253872b7ded6ec707f6ab9d46e`,
source tree `496ec9e92483946e26b319bac72d81449b4a1792`, optimized XD
binary SHA-256 `fef2d02bcd17d0e59e9ff11ca7bea0c3128b22901e39a759b8644234cdbc98c9`.
The full pairs completed as RK2 job 361396 (8:04) and RK3 job 361398
(8:37), both P-debug, eight ranks, exit 0. An earlier RK3 P-test job 361397
was cancelled while pending because its nodes were reserved. Raw downloads
are `/home/kosuke/simulation/wor224_wenomz_runs_20261210/`; the exact
Slurm scripts, configure/build logs, input hashes, source/binary hashes,
solver logs, resources and HDFs are preserved there. Regenerate the CSV and
figures with:

```bash
python3 tst/nrfld_validation/wor221_226_20261209/wor224_recon_rk_matrix/wenomz_addition_20261210/analyze_and_plot.py \
  /home/kosuke/simulation/wor224_wenomz_runs_20261210/full_rk2_job361396 \
  /home/kosuke/simulation/wor224_wenomz_runs_20261210/full_rk3_job361398
```

| Reconstruction | RK | Tgas frame-contrast L1 | Erad frame-contrast L1 | max abs Delta-v/vadv | max pointwise Tgas difference [%] |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 | 2 | 0.001352826 | 0.001467552 | 0.003141944 | 0.047909 |
| WENO-Z | 2 | 0.000305389 | 0.000234051 | 0.005053620 | 0.011027 |
| WENO-MZ | 2 | 0.000095173 | 0.000076835 | 0.001994131 | 0.004594 |
| WENO-MZ | 3 | 0.000095951 | 0.000077472 | 0.001994527 | 0.004598 |

All four WENO-MZ full cases reached the same physical end time. They had
positive rho, Tgas and Erad, zero transverse variation in the saved fields,
and maximum accepted nonlinear and true linear residuals below `1e-8`.
The static case used one accepted backward retry in each RK series; the
moving cases used none. Maximum absolute mass and total-energy drift were
`4.1e-13` and `4.4e-13`. No failed run is included. The WENO-MZ cases use
the new isolated binary; the ten archived curves use their recorded prior
binaries. The old reconstruction paths were not modified by this branch.

The main six-method, two-RK figure is
`results/wor224_recon_rk_matrix_residuals_with_wenomz.pdf`.
The companion `results/wor224_pulse_pointwise_Tgas_percent_with_wenomz.pdf`
uses the adopted paper figure's pointwise normalization. WENO-MZ has the
smallest frame-difference metrics in this 128-cell matrix, but this is a
frame-consistency result, not a test against an independent absolute
solution. It is supplementary; no existing paper figure or adopted code
setting is changed automatically.

## Paper figure normalization and 50-node block size

The adopted 512³ pulse figure plots the pointwise percentage
`100*(T_moving,aligned - T_static)/T_static`. Its saved profile has maximum
absolute Tgas difference `0.002303676%` at `x=-83 cm`. The ten-series
reconstruction figure instead plots the temperature difference divided by
the **maximum static pulse contrast** `A_T=max_x|T_static-T0|`, as a
dimensionless number. These plotted values cannot be compared as percents.
Recomputing the 128×8×8 `xorder=2`/RK2 profile using the adopted figure's
pointwise definition gives `0.047908662%` at `x=-140 cm`, about 20.8 times
larger than the 512³ value. The physical input, RK2, CFL and end time match;
the x resolution is 8 cm versus 2 cm, and the MeshBlock sizes differ. The
comparison is consistent with a resolution effect but does not isolate each
grid/layout contribution.

The separate WOR-223 **50-node uniform weak-scaling** input sets each
MeshBlock to `64³` cells, one per rank (`wor223_base_weak64.input`). The
adopted WOR-211 512³ pulse production input uses `32³` MeshBlocks.
