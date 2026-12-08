# WOR-217: closed gas–radiation exchange

Status: independent ODE comparison completed on 2026-12-09. This is a
verification-only problem generator, not a change to the production FLD solver.

## Equations and independent reference

With a uniform periodic state, zero velocity, no radiation force and diffusion
disabled, the code's implicit exchange equation reduces to

\[
 \dot e_g=-c\sigma_P[a_r((\gamma-1)e_g/\rho)^4-E_r],\qquad
 \dot E_r=-\dot e_g,\quad U=e_g+E_r=\mathrm{constant}.
\]

The equilibrium is the unique positive root of
\(e_{g,\mathrm{eq}}+a_r[(\gamma-1)e_{g,\mathrm{eq}}/\rho]^4=U\).
The coupled linear relaxation time at that root is
\[
 t_{\rm rel}=\{c\sigma_P[1+4a_r(\gamma-1)^4
 e_{g,\mathrm{eq}}^3/\rho^4]\}^{-1}.
\]
This includes the radiation heat capacity and is distinct from the fixed
radiation bath relaxation time. `closed_exchange_study.py` integrates the
one-variable conservative ODE independently with SciPy DOP853 at relative
tolerance \(2\times10^{-13}\) and solves the equilibrium root with Brent's
method. A second Radau integration at relative tolerance
\(2\times10^{-12}\) agrees to within \(10^{-9}\) throughout every sampled
trajectory. Constants follow `src/fld/fld.cpp:526-558`.

## Reproduction

Base source HEAD before verification additions:
`54494e9ee31c8abf87e2a7b9429748516383dd5d`;
base production `src` tree:
`62db17d416cd7f2e733b134d95f939a7c33746cf`.
Verification build uses `g++/mpicxx -O3`, adiabatic EOS, `-nrmgfld -hdf5
-h5double -mpi`, HLLC, and verification-only
`src/pgen/nrfld_closed_exchange_verify.cpp`. Binary SHA-256 is
`276b72649c7cbc698ac0d6a60ea7897f6324eff2cd8e77edaad218accf9f33c8`.
All exact commands, input SHA and constants are in
`closed_exchange_manifest.json`; raw logs, histories, initial/final HDF are in
`/home/kosuke/simulation/wor213_runs_20261209/closed_exchange_final_crosschecked`.
The two initial states are `(rho,p,Er)=(1,1,0.1)` and `(1,0.1,1)` in code
units. The 8³ periodic box has side length 8, cubic cells and a single cubic
MeshBlock. Enlarging this *uniform* box keeps the no-transport problem
unchanged and lets the hydro CFL permit an implicit step of 0.2. We used
`dt=0.0005,0.002,0.02,0.2` and final time 0.2. The `dt=0.02` case has a
near-zero final step caused by floating-point time arithmetic; the actual
step count and interval are in the CSV and histories.

## Results

`closed_exchange_summary.csv` contains all eight cases. For the hot gas,
\(e_{g,eq}=1.21206417\), \(E_{r,eq}=0.38793583\), and
\(t_{rel}=0.04218086\). For the cold gas, these are 0.98250623,
0.16749377, and 0.05718688. The gas L-infinity error relative to the ODE
falls from 0.003017 to 0.000769 (hot) and from 0.003788 to 0.000954
(cold) when `dt` decreases fourfold from 0.002 to 0.0005. Thus the
observed temporal error is approximately first order on this test.
`dt=0.2` exceeds the coupled relaxation time by factors 4.74 and 3.50;
the solution remains positive and conserves total energy but retains
substantial temporal error (0.0467 hot, 0.1629 cold). Do not cite the stiff
one-step result as an accurate time history.

Across all runs, the maximum drift of volume-normalized \(e_g+E_r\) is
\(2.11\times10^{-14}\), all energies remain positive, and Newton converges
in at most four iterations per step. The final HDF arrays for the finest
time-step runs are uniform to their stored precision. The exact trial logs
show no retry or backup. `closed_exchange.pdf` plots the ODE and the time
step sweep.

## Paper-ready text and caption

> We tested the fully coupled matter–radiation exchange in a uniform periodic
> box against an independently integrated conservative ODE. Both gas and
> radiation energies evolve while their sum remains constant. The equilibrium
> and coupled relaxation time include the finite radiation heat capacity.
> Decreasing the time step by a factor of four reduces the maximum energy
> error by approximately a factor of four for both heating and cooling, while
> the total-energy drift remains below \(2.2\times10^{-14}\) in code units.

Caption: *Closed-box gas–radiation energy exchange for initially hot (left)
and cold (right) gas. The black curve is an independently integrated
conservative ODE, symbols show FLD results for four time steps, and dotted
lines show the joint equilibrium. The largest time step exceeds the coupled
relaxation time and illustrates time-discretization error without loss of
positivity or conservation.*

Adoption: suitable as a fully coupled exchange verification figure or
supplemental result. The large-step curves illustrate robustness only.
