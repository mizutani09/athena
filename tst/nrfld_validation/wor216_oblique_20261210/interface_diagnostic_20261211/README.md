# WOR-216: why the 3D oblique SMR L1 exceeds coarse uniform

Investigation date: 2026-12-11. This is a verification-only addition. No
production solver source, default, or published figure was changed.

## Matched comparison

The mode is `Er=1+0.05 cos(2 pi[x+y/1.75+z/1.75])`, with a fixed x-normal SMR
slab `0.25 <= x <= 0.75`, constant `D=0.06245676208333333`, periodic box
`1 x 1.75 x 1.75`, 12 backward-Euler steps of `dt=0.00025` to `t=0.003`.
The reference is the Fourier backward-Euler solution averaged exactly over
each cell, including the sinc factors in all active directions. The `N=64`
SMR run has coarse spacing `1/64` and fine spacing `1/128`. Thus the `N=32`
uniform control has the *same spacing as the SMR coarse region*, while the
`N=64` uniform control has the same spacing as its fine region.

| Run | Global volume-weighted L1 |
| --- | ---: |
| Uniform, spacing 1/64 | 2.26214936e-7 |
| Uniform, spacing 1/128 | 5.65934086e-8 |
| SMR, reconstruction on, coarse/fine 1/64:1/128 | 1.21500565e-6 |
| SMR, reconstruction off, same grid | 2.12870410e-6 |

The SMR-on result is 5.37 times the matched **coarse** uniform error. Its
absolute error is therefore genuinely worse for this test, rather than a
mislabelled grid comparison. The 2/N-wide band around the two interfaces
occupies 12.5% of the domain volume but contributes 84.73% of the SMR-on
global L1. Outside that band the conditional L1 is 2.12071e-7, comparable to
the matched coarse uniform L1 of 2.26215e-7. The large excess is localized
to the refinement boundaries. See `results/interface_error_diagnosis.pdf`.

The pure normal mode `(1,0,0)` at `N=64` has SMR-on L1 `1.80338e-7`, close
to the coarse uniform `N=32` L1 `1.87548e-7`. Adding one transverse Fourier
component gives SMR-on `1.20621e-6` at `N=64`, almost the same as the 3D
value `1.21501e-6`. The effect is not specific to the second transverse
direction. At a normal-only cosine interface at x=0.25 or 0.75 the normal
curvature vanishes, suppressing the leading term below.

## Operator audit and direct flux test

`src/utils/nrfld_face_reconstruction.hpp` forms a tangential offset from
sibling fine cells. `src/bvals/bvals_refine.cpp` sets the near fine ghost to
`[fine + 2 (coarse + tangential_offset)]/3`. `src/nr_multigrid/NRFLD.cpp`
uses a 4/3 factor to account for the distance `3h/4` between the coarse and
fine cell centers and shares fine-face moments with the coarse residual.
For constant D, the inward interface flux is therefore the two-point
expression

`F_in = -D (E_f - E_c - delta_tan)/(3h/4)`

in a coordinate pointing from coarse to fine. `E_c` and `E_f` are **cell
averages**. Taylor expansion of this stencil at the face, ignoring the
transverse interpolation error, gives

`(E_f-E_c)/(3h/4) = dE/dq - (h/6) d²E/dq² + O(h²)`.

Thus a nonzero normal curvature creates an O(h) *local face-flux error*.
The tangential correction removes the O(1) transverse offset but not this
normal-curvature term. This is a limitation of the current conservative
two-point coarse/fine face closure; conservation by itself does not enforce
second-order face accuracy.

To test the mechanism without altering the solver, we repeated the N=32 3D
SMR-on run with the read-only `ATHENA_NRFLD_SUBFACE_LEDGER=1`. The executable
SHA256 was `a494f6beec3ae212ee971984eda0c5ed45a69d4851d14ffb684b6152bc2f9647`;
source commit was `ed3d7546196a8ccbd27202b0f8cca63b5c007447`, src tree
`5845c84a1ec42680a3df930ef2ad202994a5846b`. The original and repeat
use the same 12-step input; the repeat adds only face diagnostics. The
25,088 logged subfaces have a mean absolute flux error of `4.25111e-4`
against the analytic BE face-average flux. Substituting exact BE **cell
averages** into the audited interface stencil predicts `5.15554e-4`, with
correlation `r=0.9674` between predicted and measured *signed flux errors*.
The difference is expected because the measured numerical state is itself
perturbed by the interface error. The correlation provides strong evidence
that the interface stencil, rather than solver nonconvergence, creates the
pattern.

An independent analytic-stencil calculation gives mean absolute interface
flux errors for the 3D mode of `5.15554e-4`, `2.57595e-4`, and `1.28775e-4`
at root N=32, 64, and 128: nearly exactly first-order locally. For the
normal-only mode the corresponding values are `4.68755e-5`, `1.17292e-5`,
and `2.93296e-6`: second-order because the leading curvature term cancels
at these particular interface positions. See
`results/analytic_stencil_scaling.csv`.

The full 3D SMR-on solution still converges globally at approximately second
order: L1 is `4.02420e-6` (N=32), `1.21501e-6` (N=64), and `3.17422e-7`
(N=128). The pairwise orders are 1.73 and 1.94. The interface error is large
but occupies a shrinking fraction of volume. The N=128 run used a different
MeshBlock side length, so the latter order is indicative rather than a
strict fixed-block convergence measurement.

The existing quality gate found positive Er, energy drift below 4.35e-15,
shared-face flux cancellation below 2.45e-14 in units D A |k|, and Newton
and true-FGMRES residual convergence on every step. No automatic tangential
retry was triggered. These checks rule out the obvious conservation,
positivity, and failed-solve explanations; they do not imply high accuracy.

## Interpretation and publication limit

This is a **real accuracy limitation** of the present SMR interface closure
for oblique smooth modes. It is not evidence of an unstable calculation or
a failed linear solve. Tangential reconstruction helps substantially: at
N=64 it lowers L1 from 2.129e-6 to 1.215e-6. It does not cure the normal
curvature error. One could investigate a conservative higher-order face
gradient using additional normal-direction information in a separate solver
development branch, but no such change is validated or merged here.
Until then, do not claim that the present SMR solution is more accurate than
a coarse uniform solution for this mode. The test can still be used to report
conservation and asymptotic convergence, with this limitation stated.

## Reproducibility

- Existing full runs: `/home/kosuke/simulation/wor216_volume_runs_20261211/n32_runs/`
  and `/home/kosuke/simulation/wor216_volume_runs_20261211/xd_archived_runs/`.
- New diagnostic run: `/home/kosuke/simulation/wor216_volume_runs_20261211/interface_diagnostic_n32_on/`.
  Its `input.used`, `command.json`, source/binary hashes, log, HDF, and face
  ledger are retained there.
- Analysis: `analyze_interface.py`. Recreate with the command below.
- Figure and data: `results/interface_error_diagnosis.pdf`, `.png`,
  `x_error_profile.csv`, `metrics.csv`, and `analytic_stencil_scaling.csv`.

```bash
python3 tst/nrfld_validation/wor216_oblique_20261210/interface_diagnostic_20261211/analyze_interface.py \
  --n32 /home/kosuke/simulation/wor216_volume_runs_20261211/n32_runs \
  --n64 /home/kosuke/simulation/wor216_volume_runs_20261211/xd_archived_runs \
  --diagnostic /home/kosuke/simulation/wor216_volume_runs_20261211/interface_diagnostic_n32_on \
  --out tst/nrfld_validation/wor216_oblique_20261210/interface_diagnostic_20261211/results
```
