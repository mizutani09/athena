# WOR-214: RK2 with CFL halved at each resolution doubling

The completed standard RK2 series used `cfl_number=0.2` at each N. This
isolated follow-up uses N=64/128/256/512 with CFL=0.2/0.1/0.05/0.025 for
weak/strong radiation × fast/slow. The N=64 data are reused unchanged from the
completed standard series; only 12 higher-resolution conditions are new. The
input diff for each new condition is its `cfl_number` line, except the final
strong-slow N=512 retry also increases the stopping-cycle ceiling `nlim` from
100000 to 200000. That setting does not change the equations or timestep. The
old `dt_cap` values remain in place; `cfl_number` sets the actual timestep. The result CSV stores
the measured mean timestep to verify the intended `dt∝N^-2` scaling.

The expectation is that a first-order full-step FLD update gives an error
proportional to `dt`, while the spatial truncation error is approximately
second order. With `dt∝N^-2`, both terms can decrease approximately as
`N^-2`. A plotted slope alone does not prove the individual truncation terms.

## Provenance

- Fixed solver commit: `54494e9ee31c8abf87e2a7b9429748516383dd5d`.
- Fixed solver src tree: `62db17d416cd7f2e733b134d95f939a7c33746cf`.
- Binary SHA256: `406d35c718a952a4300e3d5f38a24645a9bb59947397e45ea0`.
- Verification PGen SHA256: `e58266e463b4a57705335504d12dbfb1197ab25d13bc93f4dccba118784c968c`.
- Local raw root: `/home/kosuke/simulation/wor214_rk2_cfl2_runs_20261217`.
- XD raw root: `/work/mizutaniks/wor214_wave_rk2_cfl2_20261217`.
- Strong fast N128 pilot job `366648`: completed, gamma excess 1.9124%, Newton
  nonconvergence 0. Standard N64 baseline gamma excess 7.8118%.
- Remaining seven N128/256 cases: P-debug job array `366652`.
- N512 fast cases: M-test-a job array `366653`.
- N512 strong slow: M-large-a job array element `366654_4` stopped at the
  `nlim=100000` cycle ceiling before the one-period `tlim`, with Slurm state
  FAILED (exit 1). It reached code time 2.0793174359334303, while the target
  was 2.4852800412145974. Full failed raw data remain on XD under
  `/work/mizutaniks/wor214_wave_rk2_cfl2_20261217/failed_runs/`.
  Locally, the log, input, resource record, partial final HDF, and its SHA are
  under `/home/kosuke/simulation/wor214_rk2_cfl2_failed_20261217/`.
  A clean retry with only `nlim=200000` changed is job `366775` on M-large-a.
- N512 weak slow: M-large-a job `366665` completed.
- N512 strong fast: M-test-a job `366653_1` completed in 28:52; the
  conditional M-large-a rescue `366680` was canceled without running.
- The initial P-large-a array `366651` and pending job `366664` were canceled
  before execution because the partition was unavailable; the corresponding
  runs were submitted to debug/test/M-large-a as recorded above.

Alfvén is not rerun because its radiative linear block is decoupled, and the
completed fixed-CFL RK2 series already measures approximately second-order
complex Fourier error. This series targets the first-order FLD time update
that dominates the magnetosonic damping-rate error at fixed CFL.

## Reproduce analysis

```bash
cd /home/kosuke/simulation/athena_wor214_rk2_20261217
python3 tst/nrfld_validation/wor214_rk2_cfl2_20261217/analyze.py
python3 tst/nrfld_validation/wor214_rk2_cfl2_20261217/compare.py
python3 tst/nrfld_validation/wor214_rk2_cfl2_20261217/make_figures.py
python3 tst/nrfld_validation/wor214_rk2_cfl2_20261217/make_report.py
python3 tst/nrfld_validation/wor214_rk2_cfl2_20261217/make_handoff.py
```

`wave_summary.csv` and `run_manifest.json` describe only the new 12 runs.
`cfl2_comparison.csv` combines these with the reused N=64 baseline and the
completed fixed-CFL RK2 series. Figures use the matched CSV. Every raw run
stores its input, setup, HDF outputs, Fourier time series, solver log, Slurm
record, module list, and SHA receipts.

## Completed results

All 12 new conditions completed. The N=512 strong-slow retry `366775` reached
the one-period `tlim` at cycle 119524 in 1:26:52. The local checks of all 36
new-run input/setup, initial HDF, and final HDF SHA receipts passed. No Newton
nonconvergence was reported. The maximum absolute relative mass and total
energy drifts were 1.55e-14 and 2.57e-12; maximum |divB| was 2.10e-9.

| Case / mode | Standard-CFL damping excess at N=512 [%] | Reduced-CFL at N=512 [%] | Reduced-CFL four-point power |
| --- | ---: | ---: | ---: |
| strong fast | 0.9110 | 0.1177 | N^-2.017 |
| strong slow | 0.6899 | 0.0934 | N^-2.154 |
| weak fast | 1.1527 | 0.1498 | N^-2.063 |
| weak slow | 1.3141 | 0.1740 | N^-2.140 |

The N=64/128/256/512 data are in `cfl2_comparison.csv`. The measured mean
timesteps fall by factors 3.998–4.000 at each N doubling. The diagrams
`figure_cfl2_damping.pdf`, `figure_cfl2_phase.pdf`, and
`figure_cfl2_actual_dt.pdf` have matching PNG versions; `make_figures.py` is
their source. `WOR214_RK2_CFL2_report.html` embeds the figures and Japanese
derivation in one file. `PLOT_CHAT_HANDOFF.md` is a paste-ready Japanese
handoff to the paper-figure chat. The observed power is a joint space/time
convergence rate because both `dt` and cell width change along this series.
