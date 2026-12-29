# WOR-247: radiation star-state exponent and wave speed

## Scope and provenance

This is a diagnostic comparison of C1, C2, and C3, not a change to the paper
solver. The independent branch `codex/wor247-star-exponent-speed-20261229`
descends from the WOR-239 diagnostic commit `37fa3b683fe2221a8bc0a89c01c79f67626b82e8`,
whose publication ancestor is `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(publication `src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`).
The C1 input is an alias for the already implemented C state. No changes were
made to `main`, the production default, or the manuscript.

| Mode | Star-state exponent β in `E*_r=E_{r,K}(ρ*_K/ρ_K)^β` | Radiation contribution to `c_eff²` |
|:--|:--|:--|
| C1 | `1+λ` | `λ(1+λ)E_r/ρ` |
| C2 | `ζ=(3−χ)/2` | `λ(1+λ)E_r/ρ` |
| C3 | `ζ` | `λζE_r/ρ` |

The same face `λ`, `χ`, `ζ`, total pressure, force/work, radiation transport,
diffusion, source coupling, opacity, reconstruction, integration, and nonlinear
solver are used across modes. C2−C1 isolates the exponent at a fixed wave
speed; C3−C2 isolates the speed change, including its effect on the HLLC/HLLD
star-density ratio and on a freely selected timestep. C1/C2/C3 retain the
existing fallback to upwind radiation energy if the star value is not finite or
positive. The new settings and PGen options are diagnostic and opt-in.
The WOR-238 face-closure choice is unchanged and held common.
All compared mode triplets use RK2, second-order reconstruction unless the
explicit first-order Fourier control is named, and identical solver inputs.
The shock/pulse scripts use `nrfld/nr_threshold=10⁻¹⁰`, the default FGMRES
linear target `10⁻⁸`, restart 20, and one MG V-cycle preconditioner where
the implicit solve is active. The pulse script explicitly overrides an old
zero-threshold input to `10⁻¹⁰` for this comparison. Fixed-closure wave
inputs also use `nr_threshold=10⁻¹⁰`; all exact launch arguments and input
hashes are in `command_manifest.csv.gz`.
Unless stated otherwise, an `L1` in this report is the mean absolute
difference of cell values (equal-volume grids), in code units; `max` is the
largest cellwise absolute difference. It is not a percentage error.

## Frozen-coefficient characteristic structure

The tested closure uses `λ(R)=(2+R)/(6+3R+R²)`,
`χ=λ+(λR)²`, and `ζ=(3−χ)/2`.
For primitive variables `q=(ρ,u,p,E_r)` and frozen `λ,ζ`, the 1-D matrix is
the one in [Zhang et al., CASTRO II, Eq. 25](https://ccse.lbl.gov/Publications/wqzhang/castro2.pdf#page=3),
written in the variables used here:

```text
A = [ u   ρ    0      0      ]
    [ 0   u   1/ρ    λ/ρ    ]
    [ 0   γp   u      0      ]
    [ 0   ζEr  0    (ζ−λ)u ] .
```

With `c_g²=γp/ρ`, `ε=ζ−1−λ`, and `w=s−u`, its acoustic roots obey
`(w²−c_g²)(w−εu)−(λζE_r/ρ)w=0`. The exact radiation-to-density eigenvector
ratio is `(δE_r/E_r)/(δρ/ρ)=ζw/(w−εu)`. This agrees with independent numerical
diagonalization of the matrix. At rest, the exact acoustic coefficient is
`λζ`, and C3 matches it. At nonzero background velocity, the cubic is not
generally `s=u±c_eff`, and the exact radiation exponent is not a single
constant `ζ` or `1+λ`. Thus C3 is the consistent stationary-state estimate,
not an exact moving-state Riemann solver.

At `R=8.745`, `λ=0.09884093`, `ζ=1.07701703`, and `ε=−0.0218239`.
For the right acoustic wave at `u/c₀=0.5`, the exact eigenvector exponent is
`1.06538`. The C1 exponent error is `+0.03346`; C2/C3 have `+0.01164`.
The estimated speed errors are `+0.003002` for C1/C2 and `+0.001045` for C3.
These are *local characteristic estimates*, not measured full-scheme errors.
The full parameter scan and figure are `frozen_characteristics.csv` and
`frozen_characteristics.pdf`.

The opt-in `fld/wor247_fixed_r0` holds the *hyperbolic* face closure at a
specified `R₀`. Its guard requires the `nrfld_sound` generator,
`fixed_flux_limiter=true`, and `cut_diff=true`. This is a diagnostic frozen
system; it is not a physical variable-limiter FLD calculation. Planck coupling
is negligible in the wave inputs. Radiation pressure, force, work, and
transport remain active. The analytic reference is the cell average of the
linear eigenmode propagated at the exact eigenvalue. The small finite
amplitude introduces an `O(amplitude²)` reference limitation.
Specifically, the input uses `κ_P=10⁻²⁰` and `κ_R=10²⁰`, so the implicit
mixed-frame drift coefficient proportional to `κ_P/κ_R` is negligible.
The fixed `R₀` override applies to the explicit hyperbolic face closure and
its explicit source; it is not an override of every coefficient in the
general implicit solver.

## Fixed-closure numerical tests

`run_fixed.py` contains 168 successful HLLC-FLD runs: both acoustic families,
`u/c₀=0, ±0.5, ±1`, `N=32,64,128,256` at `R₀=8.745`, plus
`R₀=0,1,3,10,100` and timestep-halving controls. Each C1/C2/C3 triplet
uses one binary, physical time `t=0.05`, RK2, 4³ MeshBlocks, two MPI ranks, and a
common fixed `Δt=0.01/N` (or half). The initial amplitude is `10⁻⁵`, with
periodic boundaries. `R₀=0` has `ζ=1+λ=4/3`; C1/C2/C3 agree numerically.
Their N64 final primitive arrays were bitwise identical. The original
`radiation_star_state=C` and the new `C1` alias were also bitwise identical
in an N64 `R₀=8.745` control on the final diagnostic binary.
The main series is approximately second order against the exact cell-average
linear eigenmode. For example, at `R₀=8.745`, `u/c₀=0.5`, right-going wave,
`N=128`, radiation `L1` errors are approximately `5.10×10⁻⁹` for all three.
For that case, the observed `L1(E_r)` orders from N32→64, 64→128,
and 128→256 are C1 `1.99/2.02/2.10`, C2 `1.99/2.02/2.10`, and C3
`1.99/2.02/2.10`. These are spatial refinement rates at the common
`Δt∝Δx`, not orders of the frozen characteristic approximation.
The difference among modes is far below the discretization error. The CSV
also records phase, fundamental amplitude, leakage to other Fourier modes,
positivity, attempted/fallback star states, step count, and periodic mass and
total-energy balances. No fallback occurred; periodic balances remain near
roundoff (maximum relative mass `1.67×10⁻¹⁵`, total energy
`7.60×10⁻¹⁶`). These runs do not establish a practical accuracy ranking.
For the near-stationary right branch at `u/c₀=−1`, C1 has the smallest
measured `L1(E_r)` at N32–N256, although C3 has a better at-rest
characteristic-speed estimate. At N256 the errors approach the finite-amplitude
linear-reference floor, so this is not a universal ranking either.

The existing WOR-242 nonlinear fixed-`λ=1/3` wave and WOR-239 equilibrium/B=0
checks remain applicable to C1, because `C1` maps to the original mode `C`
without changing its formulas. The `R₀=0` control independently checks the
new C2/C3 dispatch against C1. This branch does not replicate every earlier
WOR-239/242 production run.

## Local Fourier stability (WOR-242 method)

`fourier_amplification.py` perturbs each of `ρ,u,p,E_r` in turn and measures
the 4×4 Fourier response after one *complete RK2 timestep* at the uniform
background `(ρ,p,E_r,u)=(0.5,0.189,0.794,−0.87)`, `N=128`,
`Δt=7.8125×10⁻⁵`, and vanishing diffusion/absorption. This extends the
WOR-242 method to C1/C2/C3 and frozen `R₀`. The second-order slope limiter
is nonlinear, so the response matrix of separate basis perturbations is not
an exact Jacobian of the full second-order scheme. Actual composite-mode
evolution is checked separately below.

At the Nyquist mode (`k=64`), the measured one-step spectral radii are:

| `R₀` | A, upwind `E_r` | C1 | C2 | C3 |
|---:|---:|---:|---:|---:|
| 0 | 1.0034844 | 0.9943012 | 0.9943012 | 0.9943012 |
| 8.745 | 1.0212152 | 0.9994813 | 0.9999068 | 0.9999825 |
| 10 | 1.0222025 | 0.9997060 | **1.0001467** | **1.0002155** |
| 12 | — | 0.9999792 | **1.0004269** | 1.0000208 |

The `R₀≈10`, `|u|≈0.87` window gives local high-wavenumber amplification
for C2/C3 while C1 damps the tested mode. Reducing `Δt` by two leaves the
inferred logarithmic growth rate per physical time essentially unchanged:
C1 `−3.76`, C2 `+1.88`, C3 `+2.76`. Amplitudes `10⁻⁸`–`10⁻⁶` give the
same response within measurement precision. At `u=0`, this local effect
vanishes. Here `c₀=0.882865`, so `u/c₀≈−0.9854`: this is a near-sonic
background where a small speed change can also change which faces use a star
state. Its dependence on `R₀` and `u` is narrow, and some larger velocities
bypass the star state entirely. The local result does not prove broad nonlinear
instability; it does rule out a blanket claim that C2/C3 improve stability.
At this Nyquist mode, setting spatial reconstruction to first order gives a
4×4 one-step response matrix bitwise identical to second order for each mode.
The pure alternating perturbation has zero second-order slopes; this local
result does not depend on a second-order slope-limiter response.
Recomputing the complete `R₀=0,8.745,10`, `k=64` mode triplets with the
final sound binary reproduced every previously recorded spectral radius
exactly (`fourier_repro_check.csv`).

`validate_fourier_long.py` initializes a real, phase-correct composite
perturbation near the growing response eigenvector and evolves it for 1000
steps at `R₀=10`. The measured final Fourier-norm ratios are C1 `0.7751`,
C2 `1.1580`, C3 `1.2404`. This confirms the sign of the growth/decay in
actual nonlinear time evolution. The response-matrix powers are not treated
as exact rate predictions for the second-order scheme. Figures:
`fourier_amplification_comparison.pdf`, `fourier_transition_window.pdf`,
and `fourier_long_validation.pdf` (with PNG copies); the per-run data and
commands are in `fourier_spectral_radius.csv`, `fourier_long_validation.csv`,
and each `raw/fourier_*/command.json`.

## Variable-limiter shock, expansion, and MHD tests

`run_variable.py` compares identical physical states and timesteps with the
actual variable limiter. Its short 1-D shock/expansion suite includes a
thick-to-thin transition, optically thinner flow, an opacity jump at
`x=0.5078125`, strong expansion, density contrast 1000, finite/stiff Planck
coupling, a translating front with/without diffusion, and a diagnostic
contact whose initial transition is tuned near `R≈5–20`. Resolution ranges
from `N=64` to `512` where appropriate, with 4³ blocks and two MPI ranks.
The inputs, exact command lines, logs, and primitive outputs are preserved
under `raw/`; the compact results and figures are `variable_results.csv`,
`variable_comparison.csv`, `variable_profiles.csv.gz`,
`variable_limiter_comparison.pdf`, and `variable_spatial_differences.pdf`.

In the initial transition, `N=256`, the C2−C1 radiation `L1` difference is
`7.38×10⁻⁹`; C3−C2 is `1.40×10⁻⁹`. The same-mode N256-to-N512 difference
is `7.13×10⁻⁴`. At the opacity jump, N128 C2−C1 and C3−C2 differences are
`4.32×10⁻⁸` and `1.06×10⁻⁸`; the same-mode N128-to-N512 difference is
`4.72×10⁻³`. In the translating *no-diffusion* case, N128 C2−C1 is larger,
`9.64×10⁻⁷`, yet still below the N128-to-N256 difference `5.57×10⁻⁴`.
The small differences do not determine which method is more accurate without
an independent high-quality variable-limiter reference. The plots show where
the method differences occur relative to the radiation front.

The tuned `contact_transition` case forces the two conditions to overlap:
at N128, 8192 cumulative attempted faces have `R∈[5,20]` *and*
`|ρ*/ρ−1|≥0.1`; no star fallback occurs. At N256, C2−C1 has
`L1(E_r)=5.36×10⁻⁶` and C3−C2 has `3.50×10⁻⁷`.
Thus the exponent change has about 15 times the integrated effect of the
speed change in this specific run; the comparison is sequential and
nonlinear, not a decomposition into universally additive error terms.
The C1 N256-to-N512 difference is `4.63×10⁻⁴`, about 87 times the C2−C1
difference. The method difference is concentrated in a few cells at the
contact; the maximum C2−C1 difference is `6.62×10⁻⁴` at N256. The
discontinuous front and its resolution-dependent cell location make these
differences to N512 unsuitable for a monotonic order estimate. The plot is
`contact_transition_comparison.pdf` (and PNG). A high-resolution contact is
still not an independent exact solution, so these runs expose sensitivity
without establishing an accuracy winner.
To quantify C3's effect on the star-density ratio itself,
`face_ratio_control.py` evaluates the *same HLLC formulas* at the initial
`x=0.5` MeshBlock face using the stored left/right cell states and the
source's adjacent-cell closure average. The initial PLM slopes on each side
of the jump are zero. At N128, `R_left=4.8`, `R_right=19.2`, face
`λ=0.1027923`, `ζ=1.0857611`; C2 gives `r=0.7749140` and C3 gives
`r=0.7746365`, a change of `−2.77×10⁻⁴` (`−0.036%`).
At N256 and N512 the changes are `−1.55×10⁻⁴` and `−5.96×10⁻⁵`.
At a discontinuity the cell-estimated `R` scales with `1/Δx`: the initial
two adjacent values become `19.2` and `76.8` at N512, moving the strongest
jump out of the `R∈[5,20]` transition window. Thus this tuned jump is a
sensitivity test, not a fixed-smooth-profile spatial-convergence test.
This is a single initial-face algebra check, not a time-integrated
distribution of all actual solver faces (`face_ratio_control.csv`).

All completed short HD cases had positive `ρ,p,E_r`, no star fallback, and
no reported Newton failure. Their fixed boundary conditions permit net
mass/energy flux; the final-minus-initial integrals in `variable_results.csv`
are *not conservation errors*. The periodic 3-D pulse below supplies a closed
balance check. The diagnostic counts `R5_20_face_attempts` and
`R5_20_r001/r01/r1` report how often an attempted star update had
`R∈[5,20]` and `|ρ*/ρ−1|≥0.001,0.01,0.1`; they do not replace a full
distribution of face `r`.
They are cumulative attempts over all RK stages and steps, not unique faces.
`run_partition.py` repeated the N128 tuned contact on one rank without
changing its 4³ MeshBlocks; all C1/C2/C3 final `ρ,p,u,E_r` arrays were
bitwise identical to the corresponding two-rank results
(`partition_results.csv`). This checks the exercised HLLC MeshBlock/MPI
path, not arbitrary AMR interfaces.

`run_mhd.py` compiled the HLLD-FLD path and ran B=0 and finite-B
(`B_x=B_y=0.15`, `B_z=0.05`) controls for all C modes. All six runs completed
with positive states. `mhd_results.csv` records a cell-centered Bx spread of
about `1.4×10⁻⁷` in the finite-B tests, but this is not a face-centered
divergence measurement. It is a code-path check, not a rigorous MHD accuracy
or CT validation.

## Three-dimensional oblique, periodic variable-limiter control

`run_oblique_pulse.py` uses a smooth spherical thermal/radiation pulse in a
periodic cube and diagonal flow (`v_1=v_2=v_3`). It enables the actual
variable limiter and mixed-frame transport, with no implicit diffusion for
this hyperbolic isolation test. The opacity mass coefficient is `0.005`,
the input has `T₀=10⁷`, `T₁=1.2×10⁷`, `ρ₀=1.2`, width `8`, and
speed parameter `v₀=2×10⁷`. Planck opacity equals Rosseland opacity, and
`t=1` is reached with a common fixed `Δt=0.16/N` per resolution.
The `16³`, `32³`, and `64³` series use 8³ MeshBlocks,
four MPI ranks, RK2, and the same binary. The reconstructed
`R∈[5,20]` cell/face counts, star-state attempts, positive-state minima,
wall time, process RSS, and periodic mass/total-energy balances are in
`oblique_results.csv`; full-field comparisons and images are generated by
`plot_oblique.py`.
The PGen samples the smooth initial profile at cell centers, so its
N16/N32/N64 self-difference includes initial quadrature error as well as
subsequent discretization error. It is not an independent analytic reference.
At N64 all three modes reached `t=1` after 401 reported cycles. The maximum
cell-estimated `R` was about 17.4; about 15,842 cells had `R∈[5,20]`.
There were about 41.86 million cumulative star attempts in that face range,
of which about 5,300 had `|ρ*/ρ−1|≥0.01`; none had a fallback.
The full-volume radiation `L1` differences were C2−C1 `9.52×10⁻⁸` and
C3−C2 `1.07×10⁻⁹`; the C1 N32-to-N64 difference was `4.22×10⁻⁵`.
The maximum local C2−C1 difference was `1.25×10⁻⁴` at the pulse center,
about `0.062%` of the C1 final pulse contrast (`max E_r−min E_r≈0.2024`),
but its integrated difference remains about 440 times smaller than the
N32-to-N64 spatial difference. The C2−C1 full-volume difference rises
from N32 to N64, so a simple convergence order for *the difference of
methods* is not supported; the
localized central feature is visible in the map. All runs retained positive
fields, had Newton convergence (at most two iterations per reported solve), and
preserved periodic mass and total energy to roundoff. The spatial location
of the transition and method differences is shown in
`oblique_transition_map.pdf`; `oblique_comparison.pdf` compares whole-volume
errors and the pulse profile. The compact float64 fields
`oblique_fields_N16/32/64.npz` permit plot reproduction without the much
larger HDF5 outputs.
The single N64 launch per mode took C1/C2/C3 `512.4/506.7/510.7 s` and
reported peak process RSS about `470 MiB` each; these are not replicated
timing estimates and do not imply a performance ranking. GNU `time` reports
the peak of the launched process tree, not a measured simultaneous node-wide
memory sum across ranks.
Six preparatory N16 runs are in `oblique_pilots.csv`: the first speed was
supersonic and bypassed every star state, while the slower opacity-0.01
control reached only `R≈4.75`. They motivated the reported slower,
opacity-0.005 transition series and are excluded from its comparisons.

## Cost and practical timestep

`run_performance.py` performs five separate launches per mode on the same
N256 transition case. Median wall times are C1 `6.794 s` (range
`6.672–7.161 s`), C2 `6.876 s` (`6.627–7.188 s`), and C3 `7.055 s`
(`6.961–7.169 s`), with overlapping observed ranges. Peak *process* RSS is about
67 MiB in each case. These small runs do not resolve a meaningful performance
winner. C2/C3 add one `pow` with a different exponent but do not change the
storage layout. `run_adaptive.py` separately measures free-CFL step counts,
because a fixed timestep cannot expose the C3 wave-speed effect on `Δt`.
At CFL 0.05, all modes took 9 steps for the transition, opacity jump, and
tuned contact, and 14 for the translating no-diffusion front. The C3 maximum
step on the transition was about 0.045% shorter than C1; the integer step
counts were unchanged. All adaptive runs completed with positive states and
no reported Newton failure. These intentionally larger timesteps are a cost
control; their final fields are not the fixed-`Δt` accuracy reference.
Results are in `adaptive_results.csv`. These measurements are local and should
not be extrapolated to a 3-D production cost model.

## Recommendation and limits

**Retain C1 as the conservative reference.** C3 has the most faithful
stationary frozen-coefficient acoustic speed, and C2/C3 have an exponent
closer to the moving-state right acoustic eigenvector in the tested example.
Those local analytic improvements have not produced a resolved whole-scheme
accuracy advantage on the variable-limiter suite; C2/C3 instead exhibit a
small but reproducible grid-scale amplification in a narrow moving frozen
state. C1 is robust in the completed comparisons and costs essentially the
same. A broader nonlinear reference study would be needed before selecting
C2 or C3 for publication calculations. None of these diagnostic results
requires recomputing existing paper figures under the current source and
settings. A later author decision to change the publication star-state
selection would require its own figure-reuse assessment. The production
source, default selection, and physical inputs were not changed here.

No method here is an exact variable-limiter Riemann solution. The local
frozen-closure analysis does not include derivatives of `λ(R)` or `ζ(R)`;
the variable-limiter experiments do. The 3-D pulse is a hyperbolic diagnostic
with diffusion disabled; diffusion-active HD shocks are tested separately.
The MHD tests are small and do not establish AMR or strong-field behavior.

## Reproduction

From the branch root, with Python packages `numpy`, `h5py`, and
`matplotlib`, build the indicated diagnostic PGen and execute scripts in
the following order. Raw folders contain their `input.in`, `command.json`,
`run.log`, and outputs. The plots are regenerated from the CSV/raw files.

```sh
python3 configure.py --prob=nrfld_sound --eos=adiabatic -nrmgfld -hdf5 -h5double -mpi --flux=hllc
make -j4
python3 tst/nrfld_validation/wor247_star_20261229/run_fixed.py --set all
python3 tst/nrfld_validation/wor247_star_20261229/frozen_theory.py
python3 tst/nrfld_validation/wor247_star_20261229/plot_fixed.py
python3 tst/nrfld_validation/wor247_star_20261229/replay_fourier_matrix.py
python3 tst/nrfld_validation/wor247_star_20261229/validate_fourier_long.py
python3 tst/nrfld_validation/wor247_star_20261229/plot_fourier.py
python3 tst/nrfld_validation/wor247_star_20261229/plot_fourier_window.py
python3 configure.py --prob=nrfld_shock_tube --eos=adiabatic -nrmgfld -hdf5 -h5double -mpi --flux=hllc
make -j4
python3 tst/nrfld_validation/wor247_star_20261229/run_variable.py --set all
python3 tst/nrfld_validation/wor247_star_20261229/face_ratio_control.py
python3 tst/nrfld_validation/wor247_star_20261229/run_adaptive.py
python3 tst/nrfld_validation/wor247_star_20261229/run_performance.py
python3 tst/nrfld_validation/wor247_star_20261229/plot_cost.py
python3 tst/nrfld_validation/wor247_star_20261229/run_partition.py
python3 tst/nrfld_validation/wor247_star_20261229/export_profiles.py
python3 tst/nrfld_validation/wor247_star_20261229/plot_variable.py
python3 tst/nrfld_validation/wor247_star_20261229/plot_contact.py
python3 configure.py --prob=nrfld_shock_tube --eos=adiabatic -nrmgfld -hdf5 -h5double -mpi -b --flux=hlld_fld
make -j4
python3 tst/nrfld_validation/wor247_star_20261229/run_mhd.py
python3 configure.py --prob=nrfld_advect_radiation_pulse --eos=adiabatic -nrmgfld -hdf5 -h5double -mpi --flux=hllc
make -j4
python3 tst/nrfld_validation/wor247_star_20261229/run_oblique_pulse.py --n 16 32 64
python3 tst/nrfld_validation/wor247_star_20261229/export_oblique_compact.py
python3 tst/nrfld_validation/wor247_star_20261229/augment_oblique_results.py
python3 tst/nrfld_validation/wor247_star_20261229/plot_oblique.py
python3 tst/nrfld_validation/wor247_star_20261229/check_results.py
python3 tst/nrfld_validation/wor247_star_20261229/export_command_manifest.py
```

See `manifest.json` for source/binary SHA-256 values, build variants,
run-family counts, and data inventory. The raw directory is deliberately
excluded from Git because it contains large HDF5 and logs; the compact CSV,
figures, scripts, and selected compressed fields are versioned.
