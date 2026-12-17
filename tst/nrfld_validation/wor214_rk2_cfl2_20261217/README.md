# WOR-214: RK2 with CFL halved at each resolution doubling

The completed standard RK2 series used `cfl_number=0.2` at each N. This
isolated follow-up uses N=64/128/256/512 with CFL=0.2/0.1/0.05/0.025 for
weak/strong radiation × fast/slow. The N=64 data are reused unchanged from the
completed standard series; only 12 higher-resolution runs are new. The input
diff for every new run is exactly one `cfl_number` line. The old `dt_cap` values
remain in place; `cfl_number` sets the actual timestep. The result CSV stores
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
- N512 slow cases: M-large-a job array `366654`.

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
```

`wave_summary.csv` and `run_manifest.json` describe only the new 12 runs.
`cfl2_comparison.csv` combines these with the reused N=64 baseline and the
completed fixed-CFL RK2 series. Figures use the matched CSV. Every raw run
stores its input, setup, HDF outputs, Fourier time series, solver log, Slurm
record, module list, and SHA receipts.
