# WOR-216 shifted Gaussian: error, stability, and cost

## Scope and provenance

The publication solver and its defaults were not modified. The original
short-time sweep is archived at
`/mnt/d/output/simulation/wor216_shifted_pulse_20261218` (105/105 valid),
with verification source commit `a959caa90a320c1327eab779f3da63eb8127a54c`
and binary SHA-256 `93424365c1e5df63ea2bfa68870041dfb163f6d7fd06c6c267faaad104be70a4`.
The present raw runs, inputs, Slurm scripts, logs, per-rank timers, HDF files,
CSVs, plots, and self-contained Japanese HTML are at
`/mnt/d/output/simulation/wor216_shifted_root_cause_20261218`.

The experiment uses a periodic unit cube, a 3-D Gaussian Er pulse of amplitude
0.05 and width 0.06, and initial density
`rho(x)=1/[1+0.5*cos(2*pi*x)]`. Constant opacity makes the *initial*
diffusion coefficient proportional to `1/rho`, with limiter fixed to 1/3.
The gas pressure starts at 100 and velocity at zero. There is no radiation
force or thermal exchange. The original runs still evolve HD, which matters
at late times. All short runs use `dt=0.00025`, 12 steps, and `t=0.003`.
Newton and FGMRES tolerances are 1e-10; no solver thresholds were relaxed.

## What the results establish

1. Short-time L1 error: the original central refined cube leaves 48–91% of
   the L1 error on the coarse side for displaced pulses. Moving the same
   refined volume to the pulse reduces L1 by 2.5–4.7 times at `t=0.003`.
   The density changes by at most `7.8e-16` over this short interval, so the
   static-density Fourier-Galerkin backward-Euler cell-average reference is
   valid for this comparison.
2. The moved fine-grid cases are *not* stable with evolving HD over the longer
   interval. Face and corner placements fail at cycle 54 (3/3 each); the
   diagonal placement fails at cycle 64 (3/3). The gas density starts a
   checkerboard-like growth near a coarse/fine corner before Er does. At
   `t=0.016`, max absolute density change is 0.379 and Er lies in
   `[0.8274,1.2085]`. Off/on tangential reconstruction and guarded normal
   quadratic give bitwise-identical density fields and the same failure
   cycle. Their converged FLD solves do not prevent an unstable HD state.
3. The causality controls are decisive for this test: `hydro/active=fixed`
   with the same variable coefficient, mesh and dt finishes 120 steps to
   `t=0.03`, keeping density exactly fixed. Removing the Er pulse while
   evolving HD still fails at cycle 64. Uniform U64/U128, one-level-coarser
   moved SMR, and half-dt moved SMR also finish. Constant-coefficient controls
   also finish, but they make density uniform as well, so they do not isolate
   the coefficient gradient by themselves. The exact HD amplification
   mechanism and stability boundary remain for a separate HD/SMR audit.
   RK3 at the original dt also finishes with density stationary to roundoff;
   its L1 is the same as the fixed-HD run to the displayed precision.
4. With the physically intended fixed medium, the diagonal SMR S64/128 at
   `t=0.03` has L1 `1.562679e-7` over 491,520 active cells. Uniform U64 has
   L1 `5.557940e-7` over 262,144 cells; uniform U128 has L1 `1.397891e-7`
   over 2,097,152 cells. The SMR error is 3.56 times smaller than uniform
   at the same coarse spacing and within 12% of uniform at the same finest
   spacing using 4.27 times fewer active cells. This is an accuracy versus
   cell-count result; the measured wall comparison is in the CSV/HTML.
5. The original `SyncInterfaceFaceMoments` loops over all cells and six faces
   even though the default interface exchange needs only face-adjacent cells.
   A *separate* single-change experimental branch `4100526eeca5d9320cdcc3526aa2e0cb77d54bd6`
   restricts that loop. At 64 MPI ranks on the same XD node, its final HDF
   `user_out_var` is bitwise identical and its FGMRES iteration counts are
   unchanged for 120 steps. Median no-output wall changes from 0.3146 to
   0.0970 s/step for 120 blocks of 16^3 cells (3.24x), and from 0.4172 to
   0.2211 s/step for 960 blocks of 8^3 cells (1.89x). The moved unstable case
   still fails at cycle 64 after this change. This is a performance patch
   candidate, not a physical fix, and has not been merged into production.
6. A dedicated fixed-medium 120-step comparison gives 21/21 valid runs, with
   three independent timing repeats per grid and implementation. The original
   moved SMR takes median 0.3841 s/step while U128 takes 0.1802 s/step,
   despite SMR's 4.27 times fewer active cells. The face-only loop change
   cuts moved SMR to 0.1919 s/step, still about 7% slower than U128 at
   0.1795 s/step. Central SMR takes 0.0948 s/step with the face-only change
   but has 2.29 times the moved-SMR L1 error. Central and moved SMR have the
   same 491,520 active cells, but use 120 16^3 and 960 8^3 MeshBlocks,
   respectively. The extra interface/block overhead and FGMRES work explain
   why cell-count savings do not become wall-time savings in this setup.
   Final HDF datasets and iteration counts are identical between the original
   and face-only binaries for corresponding grids. This experiment does not
   yet establish a wall-time advantage for SMR at U128-like accuracy.
7. Slurm step MaxRSS is lower for SMR, but far less than the active-cell ratio:
   median U128 16.14 GiB (6 runs), moved SMR 13.73 GiB (3 runs), and central
   SMR 11.15 GiB (3 runs). Thus moved SMR saves about 15% of measured step
   peak RSS compared with U128, despite using 4.27 times fewer active cells.
   The Slurm value is a job-step accounting measurement, not a per-rank peak
   RSS or a direct measurement of only the solution arrays. Raw sacct data and
   run-order mapping are in `results/slurm_memory_raw.psv` and
   `results/slurm_memory_mapped.csv` in the D-drive archive.
8. A Gaussian's maximum gradient lies on a shell at radius sigma, but its
   center has large curvature and a large diffusion operator. Refining only
   that shell while leaving the center coarse is not established as beneficial
   here. The observed placement result supports covering both the steep
   slopes and the relevant core/tails, keeping strong features away from the
   coarse/fine interface, and checking the diffusion-broadened profile over
   the full integration interval. No shell-only run was performed.

## Reproduction and interpretation

Run `analyze_long_instability.py`, `analyze_stability_sweep.py`,
`analyze_profile.py`, `analyze_fixed_hydro.py`, then
`make_root_cause_report.py` from this directory with the raw root as argument
and the appropriate `--out` path. The report generator's
`--original-summary` argument selects the previous 105-run CSV.
The raw root contains the exact `input.used`, binary hash, job script, rank
logs, HDF files, and per-rank timer JSON for each run. The fixed-medium
comparison uses three independent runs per grid, with run order permuted.

The long-time HD instability invalidates an unqualified recommendation to
move the refinement patch while evolving HD with the tested fixed dt. The
short-time accuracy result remains valid because the gas density is still
stationary to roundoff. For a radiation-only verification problem,
`hydro/active=fixed` expresses the intended equations directly. A coupled
RHD application requires an independent audit of HD/SMR stability and a
time-step policy based on its full explicit update.
