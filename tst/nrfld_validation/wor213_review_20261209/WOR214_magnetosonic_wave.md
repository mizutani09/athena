# WOR-214: finite-radiation-pressure fast RMHD wave, fixed solver

## Code and model audit

The solver is fixed at `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`); this branch
adds only a verification PGen, input, diagnostics, and scripts. The HLLD-FLD
Riemann speed in `src/hydro/rsolvers/mhd/hlld_fld.cpp` uses the acoustic
modulus `γP_g+λ(E_r+P_r)` in the fast-wave formula. The face momentum
pressure is `P_g+P_mag+λ E_r`, and radiation advection is gated by
`mixed_frame_transport`. The actual pilot log reports `source` radiation
pressure coupling, `pressure_flux=0`, `mixed_frame_source=1`, and
`mixed_frame_transport=1`; the source path and the Riemann estimate must be
read together. The ideal EoS is `e_g=P_g/(γ-1)`. The optically thick limit
has `λ=1/3`, `P_r=E_r/3`. The full mixed-frame switches are enabled for this
test, unlike the performance benchmark.

For a thermal exchange time much shorter than the wave period and a
diffusion time much longer, the independent LTE continuum reference is

`q=(P_g+4P_r)/(e_g+12P_r)`,
`c_eq²=[P_g+(P_g+4P_r)²/(e_g+12P_r)]/ρ`,
`c_f²=[c_eq²+v_A²+sqrt((c_eq²+v_A²)²-4c_eq²v_Ax²)]/2`.

For comparison, if *thermal exchange is negligible*, the hyperbolic
acoustic modulus is `ρ c_h²=γP_g+4P_r/3`. At the baseline state the
two fast speeds are `c_f,eq=1.836914` and `c_f,h=1.864166`; they are not
interchanged. The PGen sets a right-moving linear eigenvector with
`δρ/ρ=ε cos(kx)`, `δT/T=q δρ/ρ`, `δE_r=4E_r q δρ/ρ`,
`δu_x=c_f δρ/ρ`, `δB_y=B_y c_f² δρ/[ρ(c_f²-v_Ax²)]`, and
`δu_y=-B_x B_y c_f δρ/[ρ²(c_f²-v_Ax²)]`.
The independent `magnetosonic_linear_reference.py` evolves the six-variable
Fourier-linearized continuum system, retaining finite Planck exchange and
Rosseland diffusion. It does not reuse the discrete FLD operator.

## Time-scale and numerical conditions

Baseline: `ρ=1`, `P_g=1`, `B=(1,1,0)`, `P_r/P_g=0.30332`,
`ε=10⁻⁵`, periodic x wave of wavelength 1, Cartesian cubic cells and
8³ MeshBlocks. The grids are `16×8×8`, `32×8×8`, and `64×8×8` with
transverse extent `8/N` in each direction. They are three-dimensional
computations of an x-propagating wave oblique to the magnetic field.
The cgs units and input give wave period `0.5443914` code time,
`c_sim=1.0396864×10⁴`, optical depths `τ_P=10³` and `τ_R=10⁶`
per wavelength, nominal thermal exchange time `9.62×10⁻⁸`, and
Fourier-mode diffusion time `7.309`. The finite-diffusion reference fast
eigenvalue has phase speed `1.836900` and decay rate `0.01162` per code
time. Both the quarter-period and one-period endpoints were saved.

## Results and limits

All eight final-matrix runs converged at `nr_threshold=fgmres_threshold=1e-8`
with one Newton solve per step, true linear residual below target, no
backup, finite positive gas and radiation fields. At one period, the
measured density Fourier amplitude differs from the finite-diffusion
linear reference by `-11.19%`, `-1.55%`, and `-0.243%` at N=16/32/64;
the phase difference is `-0.00770`, `-0.00679`, and `-0.00223` rad.
The full six-field Fourier relative L2 differences are `0.1115`,
`0.01675`, and `0.00325`. These decrease with refinement, but three
points are not a universal order-of-accuracy claim. The N=64 measured
one-period phase speed is `1.83889`, about `0.108%` above the LTE
inviscid speed and well separated from the no-exchange speed.

The B=0 control has measured/reference speed `1.396633/1.397522`
(`-0.064%`); the `P_r/P_g=3.03×10⁻⁵` control gives
`1.771233/1.770605` (`+0.035%`). In the main N=64 one-period run,
the face-centered `max|div B|` history value is `3.91×10⁻¹³`, the
total MHD-plus-radiation energy drift is `-3.39×10⁻¹⁵` relative, and
mass drift is at roundoff. The B=0 control gives exactly zero divB.

The report's main numerical evidence is in `magnetosonic_pilot.csv`,
`magnetosonic_controls.csv`, `magnetosonic_linear_reference.csv`, and
`magnetosonic_pilot.pdf`. The raw outputs and complete run manifest,
including binary SHA, input/PGen SHA, build configuration, and commands,
are at `/home/kosuke/simulation/wor213_runs_20261209/wave_final_v2/`.
The PGen and input are `src/pgen/nrfld_magnetosonic_verify.cpp` and
`inputs/radiation/athinput.nrfld_magnetosonic_verify`. The distinct
history-only divB diagnostic did not change final primitive or magnetic
arrays in a paired N=64 check (exact array equality).

An initial two-step pilot directory was accidentally reused for an early
one-period N=16 trial, overwriting that pilot's log and fields. The full
eight-case matrix was then rerun into fresh case directories with a saved
manifest and no further overwrite. Only that final matrix is used above.

## Paper handoff

**Candidate caption:** “Linear fast magnetosonic wave propagating along x
through an oblique magnetic field with `P_r/P_g=0.303`. The solid points
show the density Fourier error, phase speed, and amplitude after one wave
period at 16, 32, and 64 cells per wavelength. The reference is an
independently linearized LTE radiation-MHD system retaining finite thermal
exchange and diffusion. All runs used cubic cells, 8³ MeshBlocks, and
strict true-residual convergence.”

Publication status: candidate supplementary verification figure. The
three-resolution trend and controls support a quantitative single-mode
claim; avoid claiming all RMHD modes or zero finite-diffusion effects.
