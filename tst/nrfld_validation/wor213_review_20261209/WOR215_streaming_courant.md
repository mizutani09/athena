# WOR-215: streaming timestep and actual lagged diffusion flux

## Fixed-source method

The four Nx=128 cases use one new binary built from the fixed
`54494e9e` solver (`src` tree `62db17d4`) with the established
`nrfld_streaming_front` PGen. The binary SHA-256 is
`5ce6bb17b8ed5660649620a2af35a3e0cbd788f0d197e6df65c90196da984089`.
Input, binary configuration, command and full logs are in
`/home/kosuke/simulation/wor213_runs_20261209/streaming_c10_pilot/`
and `streaming_courant_sweep/`. The physical domain, step initial
state (`E_left=1`, `E_background=10⁻¹⁰`, `x₀=10 cm`), Dirichlet
boundaries, Rosseland opacity `χ_R=10⁻⁷ cm⁻¹`, and final time `2 ns`
are identical. `dx=0.78125 cm`; `C_rad=c dt/dx` is 0.05, 0.1, 1, or
10. The final fraction of a nominal timestep is respectively
0.9373, 0.4687, 0.7469, and 0.6747, inferred from the fixed-step
input, cycle count, and exact final time. All cases converged with
positive radiation energy and true FGMRES residual below target.

| `C_rad` | Steps | x90 [cm] | x50 [cm] | x10 [cm] | 10–90% width [cm] | x50−(x₀+ct) [cm] | Excess energy ahead of x₀+ct [erg cm⁻²] |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.05 | 1535 | 62.667 | 67.088 | 71.926 | 9.259 | −2.871 | 0.423 |
| 0.1 | 768 | 60.664 | 66.164 | 71.741 | 11.076 | −3.794 | 0.411 |
| 1 | 77 | 44.256 | 57.945 | 72.384 | 28.128 | −12.013 | 0.896 |
| 10 | 8 | 10.294 | 31.658 | 76.091 | 65.797 | −38.301 | 2.279 |

The ahead-energy integral is `Σ_{x_i>x₀+ct} max(E_i−E_bg,0) dx` per
unit transverse area, using output cell centers. The initial step has
zero above-background energy in that region; the background contribution
itself is `2.96875×10⁻⁹ erg cm⁻²` in each case. The left Dirichlet
boundary injects energy, so this is a propagation diagnostic, not a
closed-box conservation test. The sharp `x₀+ct` marker is a kinematic
comparison, not an exact FLD profile. The profile and log inset candidate
is `streaming_courant_profiles.pdf`; exact data are in
`streaming_courant.csv` and `streaming_courant_reduction.py`.

## Actual numerical flux versus recomputed limiter

For each final implicit step, the separate diagnostic binary saved the
*stored lagged* x-face diffusion coefficient `D_{i+1/2}` and the updated
`E_i^{n+1}`. The only source difference is allowing this existing
read-only `stage_diagnostics` path for the streaming PGen; it does not
refresh coefficients or alter the solve. For every Courant case, the
diagnostic and baseline final HDF5 field arrays agree exactly. The
diagnostic binary SHA-256 is
`8d622822643f5e8c788a9f36a52e05c404de5531ae8736dbb4b5e7b419334e0e`.

`F_{i+1/2}^{used}=-D_{i+1/2}^{lag}
(E_{i+1}^{n+1}-E_i^{n+1})/dx` and
`E_{face}^{n+1}=(E_i^{n+1}+E_{i+1}^{n+1})/2`, matching the
`FaceEnergy` arithmetic mean in `src/nr_multigrid/NRFLD.cpp`.
Adjacent blocks' stored coefficients agree at each analyzed face.
Only interior x-faces are reported. The post-update diagnostic
`λ(R^{n+1})R^{n+1}` is calculated separately from the updated gradient;
it is not the coefficient used in that implicit step.

| `C_rad` | max actual `|F|/(cE_face)` | faces >1 / 127 | max with `E_face>0.01` | faces >1 with `E_face>0.01` |
|--:|--:|--:|--:|--:|
| 0.05 | 1.1532 | 10 | 0.9979 | 0 |
| 0.1 | 1.1494 | 10 | 0.9986 | 0 |
| 1 | 1.0666 | 8 | 1.0030 | 3 |
| 10 | 0.9640 | 0 | 0.9640 | 0 |

For `C_rad=0.05`, the maximum occurs at `E_face≈1.71×10⁻⁵`, far
below the unit plateau. At `C_rad=1`, the few faces above unity at
`E_face>0.01` exceed it by at most about 0.3%; no analyzed face with
`E_face>0.1` exceeds unity. A recomputed post-update limiter is at or
below unity in every case, which does not negate the measured lagged-flux
exceedance. The full distribution and figure are
`streaming_face_flux.csv`, `streaming_flux_summary.csv`, and
`streaming_flux_factor.pdf`.

## Every-step flux and open-boundary energy audit

The final-step values above are **not** maxima over the calculation. We
reran the same four inputs with the read-only diagnostic binary and saved
the `after_implicit` lagged coefficient and updated field at **every**
step. The only input change from the previous diagnostic runs was setting
`fld/stage_diagnostic_start=0`; the environment enabled the existing
`ATHENA_NRFLD_ENERGY_LEDGER=1` and
`ATHENA_NRFLD_INTERFACE_LEDGER=1` diagnostics. The final HDF field arrays
are bitwise equal to the original fixed-source runs in all four cases.
Their HDF `uov` precision is float32, so the double-precision stage CSV,
not HDF rounding, is used for the flux and energy calculations. The stage
diagnostic samples one transverse line; its recorded min–max variation
across each x plane is at most 5.3e-13, so the one-line flux is
representative for this intended 1-D problem. This all-step logging has
large I/O overhead and is **not** a performance measurement.

| `C_rad` | Steps | All-face max `|F_used|/(cE_face)` | Max with `E_face>0.01` | Max with `E_face>0.1` | Steps with >1 and `E_face>0.1` |
|--:|--:|--:|--:|--:|--:|
| 0.05 | 1535 | 2.8428e6 | 2.866 | 0.99997 | 0 |
| 0.1 | 768 | 2.8428e6 | 33.029 | 1.01299 | 1 |
| 1 | 77 | 2.8428e6 | 10.429 | 2.51572 | 12 |
| 10 | 8 | 2.8428e6 | 3.122 | 3.12209 | 2 |

The all-face maxima occur on the **first step** at x=99.21875 cm with
`E_face≈1.7e-7`, far below the left plateau of 1. This enormous ratio is
a low-signal far-tail diagnostic, not a measured superluminal front speed.
The `E_face>0.01` maxima occur near the initial discontinuity at
x=10.9375 cm in cycles 1–2. For `C_rad=0.1`, the 33.0 maximum has
`E_face=0.0111`; the stricter `E_face>0.1` maximum is 1.013 for one step.
For `C_rad=1` and 10, the substantial-signal maxima are 2.52 and 3.12.
Thus the lagged-coefficient implicit flux can violate `|F|≤cE_face`
even where the radiation signal is not negligible. The table reports the
actual coefficient used in the implicit update with the updated gradient;
recomputing a limiter from that gradient gives a different, bounded
diagnostic. This is a limitation of the current implicit FLD
discretization, not a property of causal transport.

The same diagnostic reconstructs the **discrete** left and right boundary
face contributions per implicit step and the total radiation-energy
change. The x boundaries are fixed Dirichlet values, so boundary input
must be included. Per unit transverse area, the integrated left input,
right output (negative sign), and net radiation-energy increase are:

| `C_rad` | left [erg cm⁻²] | right [erg cm⁻²] | Δradiation [erg cm⁻²] | relative ledger residual |
|--:|--:|--:|--:|--:|
| 0.05 | +57.05539 | −0.01914 | +57.03625 | −3.70e-12 |
| 0.1 | +56.05345 | −0.03868 | +56.01477 | +1.12e-12 |
| 1 | +48.45396 | −0.39806 | +48.05590 | −2.71e-11 |
| 10 | +32.01837 | −4.37204 | +27.64633 | +1.10e-10 |

The relative residual is the sum of recorded per-step conservation
residuals divided by net boundary input; rounding and accumulation explain
its finite value. No closed-box conservation percentage is claimed.
`streaming_every_step_flux.csv`, `streaming_early_face_flux.csv`,
`streaming_global_summary.json`, and `streaming_global_flux_factor.pdf`
contain the numerical and plotting data. The full ~2 GB raw stage CSV,
inputs, logs, command manifest and final HDF remain under
`/home/kosuke/simulation/wor213_runs_20261209/streaming_global_diag_v1`.
Regeneration uses `streaming_global_diagnostic_run.py` and
`streaming_global_flux_analysis.py`; the original four input files are
archived in the diagnostic run tree. No solver algorithm or default was
changed.

## Paper handoff

Suggested wording: “At fixed Nx=128 and t=2 ns, increasing the radiation
Courant number from 0.05 to 10 increased the 50% front lag from 2.87 to
38.30 cm and broadened the 10–90% transition from 9.26 to 65.80 cm.
The maximum flux factor using the lagged coefficient and updated gradient
depends strongly on signal threshold: the first-step far tail reaches
~2.8×10⁶ at `E_face≈1.7×10⁻⁷`, while values with `E_face>0.1` reach
2.52 and 3.12 at `C_rad=1` and 10. A limiter recomputed from the updated
state remains bounded but was not the coefficient used by the solve.
The discrete boundary-flux ledger closes to better than 1.2×10⁻¹⁰
relative to net injected energy. These calculations expose the timestep
sensitivity and noncausal tails of implicit FLD without attributing them
to a causal radiation transport solver.”

Suggested extra figure caption: *Every-step maximum actual lagged-face
diffusion flux factor `|F|/(cE_face)`, where `E_face` is the arithmetic mean
of the two updated cell radiation energies. The upper panel includes all
interior faces on a log scale; the lower panel requires `E_face>0.01`.
The far-tail first-step spike is distinguished from substantial-signal
violations. The flux uses the coefficient held during the implicit solve,
not a limiter recomputed after convergence.*

Adoption: the front positions, widths, before/after coefficient distinction,
signal-qualified flux factor, and open-boundary energy budget are ready for
the paper with the stated definition and caveats. A causal transport claim
is not supported. The solver and paper TeX remain unchanged.
