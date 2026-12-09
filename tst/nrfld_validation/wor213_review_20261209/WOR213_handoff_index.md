# WOR-213 computation handoff (2026-12-09)

Execution baseline: Athena++ commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`.
Work was isolated on branch
`codex/wor213-verification-audit-20261209` in
`/home/kosuke/simulation/athena_wor213_verification_20261209`.
The branch adds verification PGens and opt-in read-only diagnostic timers
to `src`; its `HEAD:src` therefore differs from the immutable execution
tree. All production solver defaults and arithmetic remain unchanged.
The exact binary and analysis SHAs are in the per-issue manifests/reports.
No paper TeX, production branch, or upstream Athena++ was changed.

| Issue | Result and adoption | Report / plotted data |
|:--|:--|:--|
| WOR-214 finite-pressure RMHD wave | Oblique-field fast mode with finite radiation pressure, independent dispersion/eigenvector reference, resolution and B=0/small-radiation controls. Candidate supplementary verification figure; reference approximation stated. | `WOR214_magnetosonic_wave.md`, `magnetosonic_*.csv`, `magnetosonic_pilot.pdf` |
| WOR-215 streaming timestep | Four matched `C_rad=0.05,0.1,1,10` runs; the actual lagged-coefficient implicit face flux reaches flux factors 2.52/3.12 at substantial face radiation energy for `C_rad=1/10`. The finite-speed limitation should be disclosed; the diagnostics must not be described as a causal transport model. | `WOR215_streaming_courant.md`, `streaming_*csv`, `streaming_global_flux_factor.pdf` |
| WOR-202 solver tolerance | Independent Newton/FGMRES sweeps on coupled wave and short Mach-5 shock, source-level residual/acceptance audit. Equations and qualified sensitivity statements ready for Methods. The short shock sweep is a convergence test, not a stationary shock-structure result. | `WOR202_tolerance_sensitivity.md`, `tolerance_*csv` |
| WOR-216 AMR interface | Smooth fixed-limiter cosine interface study: volume-weighted AMR L1 order 1.980, 1.991 from N32/64/128; common-face flux mismatch ≤4.55e-14. Conservation and spatial order are distinct claims; nonlinear thermal-wave order remains unmeasured. | `WOR216_amr_interface_reanalysis.md`, `wor216_smooth_summary.csv`, `wor216_smooth_interface_convergence.pdf` |
| WOR-217 closed coupling | Independent ODE comparison for both gas and radiation energy, hot/cold and stiff steps. Energy drift ≤2.11e-14; temporal error follows first order where resolved. Large stiff steps retain material time-discretization error. | `WOR217_closed_exchange.md`, `closed_exchange_summary.csv`, `closed_exchange.pdf` |
| WOR-219 performance diagnostics | Adopted 90-step×10-repeat Figure 11 values remain unchanged (20-node MHD+FLD efficiency 91.89%). Iteration and phase timers extracted. Separate one-node 15-step MG timing gives 0.329–0.332 s/step, 47–49% of implicit solve, with unisolated instrumentation overhead. | `WOR219_performance_diagnostics.md`, `performance_diagnostics.csv`, `mg_fullnode_ab_reduction.csv` |
| WOR-220 application analysis | The XD archive audit qualifies 278 collapse HDF states (216 long-chain, six early/EOS-edge, 56 late); combined with 76 early history rows, Figure 12 now has 354 directly measured same-cell temperatures. The late selective-HLLE source and unknown fallback frequency remain disclosed. Later completed fixed-entropy convection extensions at t=94500/98000 yield unsmoothed HST ledgers and vertical profiles; changed-entropy experiments remain separate. No thermal-relaxation or resolution-convergence claim. | `WOR220_application_data_audit.md`, `collapse_peak_temperature_extended.csv`, `collapse_peak_temperature_extended.pdf`, `convection_latest_fixed_entropy_summary.csv`, `convection_latest_fixed_entropy_profiles.pdf` |
| WOR-218 optional Mach-5 N8192 | Fixed-source one-/two-/three-level AMR sizing pilots passed strict solver and finest-level checks. The three-level four-node/256-rank 400-cycle pilot took 0.178875 s/cycle but reached only 0.25% of the physical endpoint; about eight hours is a rough full-run projection. A restart smoke numerically reached c420 with strict convergence; its shell guard failed on a text match and a redundant second smoke was cancelled after a single-node slowdown. After author request, full N8192 continuation job 359738 and source-matched N4096 control job 359726 were submitted. They have no publication result until full strict-convergence and late steady-state checks pass. | `WOR218_mach5_feasibility.md`, `wor218_full_inputs/`, `wor218_n8192_full.sbatch`, `wor218_n4096_control_full.sbatch` |

Compact reports, plot data, scripts, Slurm recipes, and PDF candidates in
this directory are also copied to
`dropbox:AstroResearch/FLD_Paper_WOR213_Review_20261209/paper_artifacts`.
The local raw records live under
`/home/kosuke/simulation/wor213_runs_20261209`.
Two compressed raw bundles in
`dropbox:AstroResearch/FLD_Paper_WOR213_Review_20261209/raw_packages`
hold the selected completed run logs and the complete WOR-215 all-face
diagnostic records:

| Archive | SHA-256 |
|:--|:--|
| `wor213_verified_runs_v2_20261209.tar.gz` (includes 56-state WOR-220 audit) | `0960d4d96edfc32cef7d02009d7dea58d0e922949f7e3c27aeeff0585a9f81dc` |
| `wor215_streaming_allface_raw_20261209.tar.gz` | `a8d32ea4f4643518103e2d2a3509b0193e32083b204dd9d7911369c473211e9f` |
| `wor218_pilot_receipts_20261209.tar.gz` (logs/input/Slurm, raw HDF/restarts remain on XD) | `c79584a951958cc3f18bac7c3f301917994c8a1696b89d969ea622eec874235e` |
| `wor218_pilot_359428_receipts_20261209.tar.gz` (four-node final sizing pilot) | `8fa4bf31c0aae2e6178b2e234be8244c9c03494df6948e74bfe36925d947db08` |
| `wor220_latest_fixed_entropy_xd_20261209.tar.gz` (completed t=94500/98000 HDF/HST, SHA manifest) | `b342a56605d9fa874d9afa8ffb07f9049896bcc8f6b2b4574b1ad2053c136362` |
| `wor220_collapse_extended_peaks_20261209.tar.gz` (XD HDF reader output/HST/Slurm receipts; source HDFs remain on XD) | `3a8e35a31ac7fa3cbaf6a8a67ac07c31da5a935c2872b21344cfa62b098b4245` |

The WOR-220 raw accepted collapse HDFs stay in the established XD/WOR-124
archive. `all_snapshot_paths.txt` and `accepted_snapshot_peaks_extended.csv`
identify the exact saved states. The Figure 12 temperature-definition
correction and selective-HLLE source disclosure are essential to any paper
use. Wording/caption suggestions are in the per-issue reports.
