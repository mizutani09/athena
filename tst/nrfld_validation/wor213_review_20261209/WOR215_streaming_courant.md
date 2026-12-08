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

## Remaining validity work and paper handoff

The reported flux maxima are from the **final implicit step**. A
time-global maximum, especially at the initial discontinuity, needs
additional saved early-stage diagnostics. The domain has fixed radiation
boundary values, and existing logs do not contain a cumulative boundary
flux ledger; a global energy-conservation percentage would be invalid.
We have therefore not marked WOR-215 Done. A small diagnostic run can
close the boundary energy budget without changing the solver.

Suggested wording: “At fixed Nx=128 and t=2 ns, increasing the radiation
Courant number from 0.05 to 10 increased the 50% front lag from 2.87 to
38.30 cm and broadened the 10–90% transition from 9.26 to 65.80 cm.
The actual lagged-coefficient diffusion flux can marginally exceed
`cE_face` in low-signal cells, whereas a limiter recomputed from the
updated state remains bounded. The calculation demonstrates the
timestep sensitivity of this implicit FLD discretization, without
claiming causal radiation transport.”
