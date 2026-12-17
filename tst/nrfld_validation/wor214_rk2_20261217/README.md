# WOR-214: RK2 comparison against the completed VL2 periodic-wave series

This directory contains an isolated rerun of the Narechania et al. periodic
pure-mode verification with `time/integrator=rk2`. Every `input` is copied from
its matching VL2 run, replacing only `integrator = vl2` with
`integrator = rk2`. The PGen, physical state, amplitude, resolution, CFL,
time-step cap, output cadence, NR tolerances, MeshBlocks, and boundaries are
otherwise identical. `setup.json` also records the new integrator name.

## Provenance

- Fixed production solver commit: `54494e9ee31c8abf87e2a7b9429748516383dd5d`.
- Fixed production `src` tree before verification PGen: `62db17d416cd7f2e733b134d95f939a7c33746cf`.
- Reused XD binary SHA256: `406d35c718a952a4300e3d5f38a24645a9bb59947397e45cbea1169310e45ea0`.
- Verification PGen SHA256: `e58266e463b4a57705335504d12dbfb1197ab25d13bc93f4dccba118784c968c`.
- Remote root: `/work/mizutaniks/wor214_wave_rk2_20261217/`.
- Local raw input, HDF, log, and Fourier series root: `/home/kosuke/simulation/wor214_rk2_runs_20261217/` (outside git).
- Slurm pilot job: `366408`, strong-radiation fast N=64, completed. Standard series and controls: array job `366409`.

The standard series has 20 runs: weak/strong radiation × fast/slow, plus weak
radiation Alfvén, each at N=64/128/256/512. Three extra controls reproduce the
VL2 series: strong-fast N=64 with a smaller dt cap, strong-fast N=512 with a
smaller dt cap, and strong-fast N=64 at amplitude 3e-6. All runs use one wave
period. The mode initialization is the same complex radiative eigenvector as in
the VL2 series.

## Regeneration from stored raw data

```bash
cd /home/kosuke/simulation/athena_wor214_rk2_20261217
python3 tst/nrfld_validation/wor214_rk2_20261217/analyze_rk2.py
python3 tst/nrfld_validation/wor214_rk2_20261217/compare_integrators.py
python3 tst/nrfld_validation/wor214_rk2_20261217/make_comparison_figures.py
```

`analyze_rk2.py` invokes the established WOR-214 Fourier reducer on the new
raw directory. `compare_integrators.py` matches all 23 runs and writes
`rk2_vl2_comparison.csv`; it requires the original VL2 raw directory and
`wave_summary.csv`. The diagnostic plotting script reads only that matched CSV.
The run-level `run_manifest.json` records binary/PGen/input/log/initial and
final HDF SHA receipts, execution site, and Slurm job IDs.

## Completed result and figure handoff

All 23 RK2 jobs completed successfully. The 69 local input/setup, initial HDF,
and final HDF checksum checks passed. The numerical findings and interpretation
are in `RK2_RESULTS.md`; a Japanese paste-ready message for the paper-figure
chat is in `PLOT_CHAT_HANDOFF.md`. The three comparison figures are
`rk2_vl2_magnetosonic_damping.pdf`, `rk2_vl2_alfven_errors.pdf`, and
`rk2_vl2_fixed_n_timestep.pdf`, with matching PNG versions. These are
diagnostic figures; the existing manuscript figures and TeX were not edited.
