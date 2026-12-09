# WOR-224: matched radiation-pulse reconstruction × RK comparison

All 16 physical-end calculations completed on XD2000 as job **360355**
(`COMPLETED`, 01:07:51, exit 0). Each of the eight choices
`xorder={3,3f,3c,wenoz}` × `integrator={rk2,rk3}` was run in both static and
moving frames on a 128 × 8 × 8 periodic, cubic-cell mesh. All cases used the
same initial conditions, physical parameters, `cfl_number=0.03`, native
Newton–FGMRES+MG settings, double precision and final code time
`t=906.75278` (`4.8005617271e-5 s`). The imposed speed was
`v_adv=1e6 cm/s`, giving a displacement of `48.00561727097 cm`. The
cell width was `8 cm`; the entire plotted x-domain is `[-512,512] cm`.
Accepted steps varied with the CFL selection: 7157–7162 static and
7353–7358 moving.

The moving solution was interpolated periodically to `x+v_adv*t`, and its
bulk velocity was removed. For `Q=rho,Tgas,Erad`, the table reports
`sum_x |Q_moving,aligned-Q_static| / sum_x |Q_static-Q_background|`.
The last column is `max_x |([v_moving,aligned-v_adv]-v_static)/v_adv|`.
These are **frame-consistency diagnostics**, not errors against an exact or
high-resolution solution. Each row is one deterministic calculation pair;
the figure bars do not represent measurement uncertainty.

| xorder | RK | rho contrast L1 | Tgas contrast L1 | Erad contrast L1 | max abs Delta-v/v_adv |
|:--|:--|--:|--:|--:|--:|
| 3 | RK2 | 9.41134e-4 | 5.47660e-4 | 4.59882e-4 | 7.91627e-3 |
| 3 | RK3 | 1.11459e-3 | 6.66649e-4 | 5.68626e-4 | 7.90339e-3 |
| 3f | RK2 | 5.41913e-4 | 2.50150e-4 | 1.97338e-4 | 4.85349e-3 |
| 3f | RK3 | 5.48892e-4 | 2.54324e-4 | 2.00354e-4 | 4.98838e-3 |
| 3c | RK2 | 1.08838e-3 | 7.58297e-4 | 8.04156e-4 | 1.30416e-2 |
| 3c | RK3 | 1.08817e-3 | 7.55820e-4 | 8.00970e-4 | 1.32386e-2 |
| wenoz | RK2 | 5.22746e-4 | 3.05389e-4 | 2.34051e-4 | 5.05362e-3 |
| wenoz | RK3 | 5.24190e-4 | 3.05974e-4 | 2.34424e-4 | 5.05050e-3 |

`3f` gives the smallest gas-temperature, radiation-energy and velocity frame
differences in this matrix. WENO-Z gives the smallest density frame
difference. `3c` has the largest velocity frame difference. RK3 has no
consistent advantage over RK2 in this test. In the present split code the
native implicit FLD solve occurs once **after** all explicit RK stages, so
the RK3 switch does not imply globally third-order temporal accuracy.
Frame agreement alone cannot establish absolute accuracy or justify replacing
the adopted 512³ Figure 10. The adopted 512³ PPM result has a smaller max
velocity frame mismatch, `6.55668e-4 v_adv`, than any of these 128 × 8 × 8
cases; its x cell width is `2 cm` rather than `8 cm`.

## Interpretation and comparison with the adopted 512³ result

The lack of a systematic RK3 improvement is consistent with the implementation:
the explicit hydro/radiation advection uses RK stages, but the implicit FLD
update is applied once after those stages (`src/main.cpp`). Thus RK3 does not
make the full split method third-order in time. All cases reached the same
physical time; their accepted step counts differ by at most five within each
frame, so unequal end times cannot explain the ranking. This single-CFL
comparison does not measure a temporal convergence order.

Advection is physically important here: the imposed speed translates the
pulse by `48.0056 cm`, about six `8 cm` cells. It takes about 7358 steps in
the moving frame, however, giving a mean step of `6.52e-9 s` and an imposed
advection Courant number `v_adv dt/dx=8.16e-4` per step (`cfl_number=0.03`
for the full hyperbolic update). RK2 and RK3 therefore differ only slightly
in their treatment of each explicit advection step, despite the cumulative
translation. For the moving-frame temperature, the `3/rk2` versus `3/rk3`
profile L1 difference is `2.06e-5` of the `3/rk2` pulse contrast; changing
`3` to `3f` at RK2 changes it by `2.85e-3`, about 138 times more. The
static/moving **difference** can still change noticeably through subtraction
of two close profiles: for `3`, the temperature frame metric rises from
`5.48e-4` with RK2 to `6.67e-4` with RK3. The one full-step backward-Euler
implicit solve is another reason the RK3 switch alone need not improve the
full scheme. A timestep-refinement study would be required to attribute the
remaining error quantitatively to temporal integration versus reconstruction.

`3` and `3f` share the nominal PPM interface polynomial but use different
limiters. The publication `3` path applies the Colella–Sekora smooth-extremum
preserving limiter on the uniform Cartesian mesh (`src/reconstruct/ppm.cpp`).
The simplified `3f` path applies a Mignone-type monotonicity limiter which
sets both parabolic face values to the cell average when its left and right
slopes have opposite signs (`src/reconstruct/ppm_fast.cpp` and
`ppm_simple_fast.cpp`). The latter rule flattens a smooth local peak. Both
choices use primitive hydro reconstruction here; `3f` is not simply an
identical, faster implementation of `3`. The same choice also applies to the
explicit radiation face-state reconstruction, while the implicit diffusion
stencil is unchanged.

The reconstruction choices alter different operations. `3` is the publication
primitive-variable PPM. `3c` enables characteristic projection in the hydro
PPM path, while its scalar radiation closure remains on the PPM path. `3f`
uses simplified PPM and `wenoz` uses WENO-Z for the face reconstruction in
this isolated overlay. These choices affect explicit hydro and radiation
face states; they do not replace the implicit diffusion stencil. The
particularly large `3c` frame difference is therefore associated with a
changed coupled explicit update, not with a different nonlinear tolerance or
failed implicit solve. The exact truncation-error mechanism has not been
isolated. Nominal reconstruction order alone cannot rank errors for this
finite-resolution, split radiation-hydrodynamics calculation.

The signed frame-difference profiles provide a more specific check. For RK2,
the even (center-symmetric) part accounts for 94% of the L2 norm of the
temperature frame difference for `3c`, versus 69% for `3f` and 30% for
WENO-Z. The aligned moving minus static temperature peak is about `-2217 K`
for `3c` and `+168 K` for `3f`. The pulse-centroid offsets are much smaller
than the `8 cm` cell width. This is primarily a profile-shape/amplitude
difference, not a large shift caused by the alignment operation.

As a separate numerical comparator, the adopted 512³ PPM **static** x profile
was coarsened from `dx=2 cm` to `8 cm` by averaging four fine cells. Density,
momentum, gas total energy, and radiation energy were averaged; coarse
velocity and ideal-gas temperature were recovered from those averages. The
same physical end time and x-domain were used. The table gives each 128-cell
static profile's L1 difference from this coarsened profile, normalized by the
reference pulse contrast. The 512³ PPM run is **not an exact solution**, so
these numbers do not establish formal convergence or absolute correctness.
The transverse domain and MeshBlock layouts also differ between the 512³ and
128 × 8 × 8 calculations, even though their initial state is uniform in the
transverse directions.

| xorder | RK | rho relative L1 | Tgas relative L1 | Erad relative L1 | vel1 relative L1 |
|:--|:--|--:|--:|--:|--:|
| 3 | RK2 | 0.005483 | 0.003693 | 0.003522 | 0.09861 |
| 3 | RK3 | 0.005579 | 0.003834 | 0.003615 | 0.10531 |
| 3f | RK2 | 0.005795 | 0.004090 | 0.003667 | 0.10969 |
| 3f | RK3 | 0.005781 | 0.004082 | 0.003661 | 0.10948 |
| 3c | RK2 | 0.005106 | 0.003252 | 0.003090 | 0.08892 |
| 3c | RK3 | 0.005154 | 0.003272 | 0.003103 | 0.08989 |
| wenoz | RK2 | 0.007228 | 0.004569 | 0.004011 | 0.13501 |
| wenoz | RK3 | 0.007245 | 0.004576 | 0.004016 | 0.13536 |

`3c` is closest to this numerical comparator in all four fields despite its
largest static/moving frame difference. `3f` gives the best temperature,
radiation and velocity frame consistency, but is not the most accurate by
this independent comparator. Accordingly, the matrix does not justify a
production reconstruction switch or a claim that the smallest frame
difference proves the most accurate solution. The reversal is a real feature
of the two diagnostics and needs no solver-failure explanation.

## Numerical audit

- All 16 runs reached the requested final time and stored double-precision
  initial/final HDF5. Density, gas temperature, gas pressure and radiation
  energy were finite and positive in the saved states. The transverse range in the saved
  density field was exactly zero in every run.
- Every accepted Newton solve had max normalized nonlinear residual below
  `1e-8` (largest `9.99822e-9`). Every logged true FGMRES relative residual
  was below its `1e-8` target (largest `9.97497e-9`). Newton used at most
  three iterations per accepted step. No relaxed linear acceptance or fatal
  solver status was used.
- Each static run had one standard backward retry on its first step after a
  primary stagnation; all moving runs had zero retries. The retry gate was
  accepted with the logged total-energy defect below its threshold. MPI
  rank-local diagnostics interrupt part of the failed Newton text in several
  logs; `analyze_matrix.py` validates the separate retry and accepted-step
  records instead of treating the mixed stdout as a failed calculation.
- The maximum absolute relative drift of the integrated mass or total energy
  over all 16 runs was `4.38365e-13`. Accepted timesteps summed to the HDF5
  final time in every case.
- The isolated overlay's `3/rk2` final rho, Tgas, Erad and velocity arrays
  agree **exactly** (maximum difference zero in both frames) with the prior
  fixed-source PPM runs in XD job 359835. Their HDF5 file hashes differ
  because file metadata and output names differ.

## Figures and reproducibility

- `results_full/wor224_recon_rk_matrix_metrics.pdf`: the four integral/
  maximum diagnostics for all eight choices.
- `results_full/wor224_recon_rk_matrix_residuals.pdf`: signed temperature,
  radiation and velocity frame differences for RK2 and RK3, over the full
  `[-512,512] cm` domain; the velocity panel is `Delta-v/v_adv`.
- `results_full/wor224_recon_rk_matrix_metrics.csv` and eight
  `results_full/profile_<order>_<rk>.csv` files hold the plotted values.
  `results_full/source_control.json` and `results_full/manifest.json` retain
  SHA-256 and the fixed-source crosscheck.
- `results_full/comparison_to_512ppm.csv`,
  `results_full/coarsened_512ppm_static_reference.csv`, and
  `results_full/reference_comparison_manifest.json` hold the independent
  512³ numerical-comparator check. Regenerate them with
  `python3 compare_512_reference.py <WOR-211 final_profiles_512cube.csv>
  results_full results_full`. The manifest records the source CSV SHA-256.
- Regenerate with `python3
  tst/nrfld_validation/wor221_226_20261209/wor224_recon_rk_matrix/analyze_matrix.py
  <raw-full-job-directory> <output-directory> --fixed-control
  <raw-job359835-directory>`.

The publication solver source baseline is commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, source tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`. The isolated overlay
source commit is `1f8c06bfaf1d5b025b789aa2b9e95c33bde2fac7`, source tree
`e422a2b834c3f7b4c62900a2f9540a0d41bf6350`; its `3f` and WENO-Z
implementations derive from Athena++ master `053bc738d5c85dac717326b4338b34c7db4e715d`.
The overlay corrects the master scalar WENO-Z loop bound to reconstruct its
last component. This correction has **not** been merged into the production
solver. XD binary SHA-256:
`32df02c482babb21753062f249dfce465e933a119594f3fa10d8425291177949`.
The full job used 8 allocated CPUs and 8 MPI ranks on one shared P-large-a
node, `mpicxx -O3 -std=c++11 -O3`, `--nghost=3`, MPI and double HDF5.
Raw inputs, logs, Slurm record, resource reports and HDF5 are preserved at
`/work/mizutaniks/wor224_recon_rk_matrix_20261209/output/full_overlay_job360355/`
on XD and at
`/home/kosuke/simulation/wor224_recon_rk_matrix_runs_20261209/full_overlay_job360355/`
locally. Initial analysis job 360392 failed **only in parsing the interleaved
stdout**. Corrected XD analysis job **360655 completed** (exit 0), and its
eight profile CSVs and metrics CSV are byte-identical to the independently
run local analysis. The PDF/PNG bytes differ between local and XD Matplotlib
environments, while the plotted CSV values agree. Neither analysis job reran
the simulations. The successful XD analysis record is retained locally at
`/home/kosuke/simulation/wor224_recon_rk_matrix_runs_20261209/analysis_full_job360655/`.

SHA-verified copies of the full raw run, both pilots and the source archive
are also at `dropbox:raw_packages/wor224_recon_rk_matrix_20261209/`.
The compressed archive hashes, verified again by reading the Dropbox copies,
are:

| Archive | SHA-256 |
|:--|:--|
| `wor224_full_job360355.tar.gz` | `ed7fd54a769b5de9595c61d0da3e7ca096fd4b2f5825b2c73a816c907eefa2ba` |
| `wor224_pilots_jobs360310_360323.tar.gz` | `b72aec772990769eebda510ccc2caef9e96ed0a5ed22be24e436fe1f1ba30fac` |
| `wor224_overlay_source.tar.gz` | `be82a67e4376e1e9edd87c62be13a2705e6f64d5d935b9719dcffb07ea1505be` |
| `wor224_analysis_job360655.tar.gz` | `a09020485307ad98d7d6eeee704ddf54a78856546555485d72769a0e940e176d` |

Suggested supplemental caption: *Frame consistency of a radiation pulse at
fixed physical time on a 128 × 8 × 8 grid. Columns compare RK2 and RK3, and
curves show four reconstruction choices. The moving profile is shifted by
`v_adv t` using periodic linear interpolation and its bulk speed is removed.
Temperature and radiation-energy differences are divided by the peak static
pulse contrast; velocity differences are divided by `v_adv=10^6 cm/s`. The
zero line denotes exact frame agreement. The full x-domain is shown.*

**Adoption:** supplemental verification candidate only. Preserve the adopted
512³ Figure 10 and fixed production source pending author review of the
experimental `3f`/WENO-Z overlay and absolute-accuracy checks.
