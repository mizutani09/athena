# WOR-224 WENO-MZ integration audit

## Source and scope

- Publication baseline: `54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src/` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`.
- Earlier WENO-Z/PPMF experimental overlay (used in mixed-binary comparison): `1f8c06bfaf1d5b025b789aa2b9e95c33bde2fac7`, `src/` tree `e422a2b834c3f7b4c62900a2f9540a0d41bf6350`.
- Candidate source: `ab8b4fb244f2aa253872b7ded6ec707f6ab9d46e`, `src/` tree `496ec9e92483946e26b319bac72d81449b4a1792`. This audit branch adds reproducibility and report files only; it does not change the interpolation formula, solver, or default.
- The baseline-to-candidate source diff is confined to eight reconstruction/mesh files. Most of it imports upstream Athena++ `053bc738d` fast PPM and WENO code; the WENO-MZ dispatch was added in `ab8b4fb2`. The copied WENO-MZ *formula* matches upstream. Six scalar-loop bounds in `weno.cpp` differ from **upstream** `053bc738d`: `n<nu` was corrected to `n<=nu`, where `nu=GetDim4()-1`; otherwise the last scalar channel would be skipped. This correction was already present in the earlier experimental overlay `1f8c06bf`, so `ab8b4fb2` does **not** change WENO-Z's scalar loop relative to that overlay.
- The imported `weno.cpp` carries the Athena++ contributor header and repository BSD 3-Clause license. The numerical scheme is attributed to Wang, Zhao & Yuan (2024) below; no external code package or runtime library was added by the WENO-MZ dispatch.
- The scalar-loop correction applies to both optional WENO-Z and WENO-MZ paths relative to upstream `053bc738d`. In FLD, the three channels are `Er`, `lambda`, and `ARAD`; upstream `n<nu` would omit `ARAD` on interior faces. The comparison between the earlier overlay `1f8c06bf` and candidate `ab8b4fb2` isolates the WENO-MZ selector/dispatch and does not include this loop correction. The publication baseline has neither optional WENO selector.

The completed WENO-Z *static, fixed-closure* 128×8×8 pulse control was compared to the saved `1f8c06bf` field. Both reached code time `906.75278` in 7160 cycles; their double-precision `rho`, `Tgas`, `Erad`, and `vel1` arrays are bitwise identical. `inputs_small/wenoz_variable_limiter_5step.input` and `compare_wenoz_overlay.py` define a separate regression check in a variable-closure regime.

## Method and dispatch

The five cell averages `q[i-2:i+2]` reconstruct both faces of cell `i`. The WENO-MZ nonlinear weights follow Wang, Zhao & Yuan (2024), *International Journal for Numerical Methods in Fluids* **96**, 1631–1652, doi:10.1002/fld.5314, Eqs. (23), (26)–(28): `tau5=|beta0-beta2|`, `B4=(q[i-1]-2q[i]+q[i+1])²/12`, `eta=[tau5/(max(beta0,beta2)+epsilon)]^4`, `epsilon=1e-40`, `q=1`, and ideal weights `(0.1,0.6,0.3)`. The implementation is dimension by dimension and reconstructs primitive hydro variables. It does not perform characteristic projection; `xorder=3c` is a separate, unchanged PPM selection.

The cited article analyzes a finite-difference numerical-flux WENO construction. Here its nonlinear weights are applied to the existing Athena++ finite-volume *primitive cell-average to face-state* reconstruction. The spatial reconstruction uses five cells, but the full RK2 pulse calculation should not be described as a fifth-order space-time method.

`time/xorder=wenomz` is parsed as order 3. `PiecewiseParabolicX{1,2,3}` dispatches hydro/MHD to `WENOMZX{1,2,3}` and the scalar overload used by explicit FLD to the same five-point kernel. The primitive MHD path reconstructs transverse cell-centered `B`; the longitudinal face field and CT update remain the usual Athena++ path. FLD reconstructs `Er`, limiter, and closure factor in its compact face state, with block-edge closure values overwritten by matched adjacent-cell averages. The implicit Schur/Newton operator is unchanged. Passive scalars, CR and transport radiation share the scalar overload but are outside the qualified pulse/MHD/FLD matrix here.

WENO-MZ requires `NGHOST>=3`. Athena++ refinement itself requires **even** `NGHOST`, so SMR/AMR must be built with `--nghost=4` or larger even value. An intentionally attempted `--nghost=3` SMR run stopped in the existing mesh-refinement configuration check; rebuilding with 4 passed. The candidate already guards against non-Cartesian and nonuniform mesh generation. Periodic block boundaries, fixed SMR and an actual AMR de-refinement have been exercised. Other physical boundary flags are still to be checked.

At a coarse/fine interface, Athena++ supplies ghost states through the existing prolongation and flux-correction machinery. The five-cell WENO stencil can use those ghost values, but its uniform-grid high-order truncation claim does not extend unchanged across the interface. AMR compatibility here means stable execution, positive states, and the base code's conservative flux handling in the tested setting, not a demonstrated fifth-order interface scheme.

WENO-MZ weights do not prove positivity. Hydro/MHD reconstructed primitive states pass through EOS density/pressure floors. Explicit FLD cell-centered `Er` is checked before reconstruction, and the FLD HLLC/HLLD flux paths clamp reconstructed `Er` to `TINY_NUMBER` for their primary face states. There is no WENO-MZ-to-PLM troubled-cell fallback. These safeguards do not establish a positivity theorem for all strong shocks or every scalar channel. RK2 and RK3 use the same reconstruction dispatch; the RK integrator does not alter its formula.

The qualified matrix is double precision, Cartesian, uniform within each MeshBlock, and uses the standard hydro/MHD plus grey FLD paths. FLD single precision is outside the publication solver's supported configuration. General-EOS high-order reconstruction already raises the base code's documented warning; no table-EOS WENO-MZ claim is made. Passive scalars, CR, transport radiation, non-Cartesian geometry, and nonuniform mesh generators are not release-qualified by these tests. The Cartesian/uniform restrictions already have a runtime guard; no additional guard was required by the tested configurations.

## Completed small tests

Raw inputs, stdout, performance receipts and HDFs are under `/home/kosuke/simulation/wor224_integration_runs_20261210/`.

| Path | Configuration | Outcome |
|---|---|---|
| `pulse_wenomz_5step` | HD+FLD, 3D periodic, 4 MPI ranks, RK2, 128×8×8, 8³ blocks, `NGHOST=3` | 5 cycles; Newton/FGMRES converged |
| `pulse_wenomz_smr` | HD+FLD, 3D static refinement, 4 ranks, RK2, root 32×8×8, `NGHOST=4` | 5 cycles; Newton/FGMRES converged |
| `fld_amr_regrid` | HD+FLD, 3D adaptive refinement, 4 ranks, RK2, `NGHOST=4` | 6 cycles; 14 MeshBlocks destroyed on regrid; Newton converged |
| `mhd_fld` | MHD+FLD, 3D periodic, nonzero uniform B, 4 ranks, RK2, 32³ | 3 cycles; Newton/FGMRES converged |
| `hd_wave_{2,3,3f,wenoz,wenomz}` | HD without FLD, 3D periodic linear wave, 4 ranks, RK2 | All 5 choices complete 10 cycles |
| `hd_wave_wenomz_rk3` | Same HD wave with RK3 | Complete 10 cycles |
| `mhd_fieldloop` | MHD without FLD, 3D field loop, periodic, 4 ranks, RK2 | Complete 10 cycles; density/pressure positive |
| `mhd_divb_{wenomz,2}` | Test-only PGen overlay records max face-centered CT divergence | Both complete 10 cycles; final max `|div B|` = `2.23e-17` / `2.34e-17` |

`small_regression_metrics.csv`, regenerated by `summarize_small_tests.py`, gives final field mass and (for HD) gas-plus-kinetic energy drift. All six HD wave variants have absolute relative mass and total-energy drift below `5e-16` in double-precision HDF sums. Both field-loop variants have zero detected mass drift. All saved HD/MHD states have positive density and pressure. The MHD total energy is intentionally omitted from this primitive-field sum: exact CT energy accounting requires face-centered magnetic fields, not only saved cell-centered `Bcc`.

The original `inputs_small/mhd_fld.input` was borrowed verbatim from a fixed-source benchmark and retains a comment naming the template's source. Its **executed** binary and source are the candidate `ab8b4fb2`/`496ec9e9` listed in `small_test_manifest.json`; input comments are not used as execution provenance.

The `mhd_divb_build` overlay modifies only the field-loop *diagnostic PGen* to record the face-centered divergence; its `field_loop.cpp` SHA-256 is `8eea1da340bfc9e3fac8e4a95516f8acdf71e5689713a785413d7f14906939d5`. This overlay is excluded from the candidate source and the pulse comparison binary. Cell-centered divergence estimates from HDF are not a CT-divergence diagnostic.

## Pending gates

1. A fixed-source versus candidate PLM/PPM control with matched local build flags, and physical outflow boundary control.
2. The 128×8×8 four-method RK2 **static/v1** frame comparison is complete from one candidate binary. The extra v4/v8 speed sweep was canceled at the author's request on 2026-12-11: four v4 cases completed before cancellation, three v8 cases have partial output, and one was not started. The full 16-case `analyze_pulse_matrix.py` is therefore not the final gate. The raw root is `pulse_matrix_full`; verify the primary eight manifests, physical-time terminations, and solver records. A full-domain spatial comparison of the eight primary cases was generated locally as `wor224_spatial_v1_methods.{pdf,png,csv}` with `plot_wor224_spatial_methods.py`, using the paper's `figs/wor107/replot.py` typography helpers.
3. XD 512³, 32³ blocks, **10 nodes and 1024 ranks**: same-binary PLM/WENO-MZ static/v1 pilot before production. Existing WOR-211 measured 28,620/29,421 cycles for static/moving pulse and up to about 768 MiB peak per rank in a long run; four-step pilot memory was lower. Each old pulse took roughly 8 hours over two stages. The earlier 20-node allocation implied about **640 node-hours** for four new static/moving × PLM/WENO-MZ cases before queue time; the smaller pilot will refine node count and cost. The current pilot is queued as job **361983**; the previous 20-node pilot job 361868 was canceled before starting. No v4/v8 speed sweep was scheduled on XD. The pilot reuses the already-built optimized double-precision MPI/HDF5 binary from the exact `ab8b4fb2` source, SHA-256 `fef2d02bcd17d0e59e9ff11ca7bea0c3128b22901e39a759b8644234cdbc98c9`. Duplicate build jobs 361856/361860 were canceled before execution. `xd_512_production_stage.sbatch` is prepared with the old 20-node allocation and must be reviewed against pilot measurements before submission. No 512³ production result is claimed at this stage.

The 16 matched 128×8×8 inputs are stored in `inputs128/`; the four 512³ inputs in `inputs512/`. Their physical setup was copied from the earlier accepted pulse tests, with only the reconstruction selector and run identifier changed as appropriate. The unmodified candidate source archive is SHA-256 `76f35d6da450e1564faf18c8f9466f6a6646ee47fc2babf5d20804d1a0ebccb8`.

The 128-grid static/v1 check: PLM, PPM (3f), and WENO-MZ static controls have reached code time `906.75278` in 7158, 7162, and 7159 cycles. Their relative mass drifts are `-3.34e-15`, `-4.32e-15`, and `-4.71e-15`, and total-energy drifts are `-2.69e-15`, `-1.68e-16`, and `-2.86e-15`, respectively. All saved thermodynamic fields are positive, all accepted Newton states pass the parser, and maximal true linear residuals are below `4.6e-9` versus the configured `1e-8` target. These metrics were recomputed with the same `analyze_matrix.load_case` used in the final analysis.

The primary complete four-method frame pair, `v0=1e6 cm/s` (six-cell travel), gives pulse-contrast relative L1 in `(rho,Tgas,Erad)` of PLM `(1.654749e-3,1.352826e-3,1.467552e-3)`, PPM (3f) `(5.419129e-4,2.501503e-4,1.973384e-4)`, WENO-Z `(5.227460e-4,3.053890e-4,2.340507e-4)`, and WENO-MZ `(1.766011e-4,9.517267e-5,7.683525e-5)`. These agree with the earlier mixed-binary values to the digits shown. Moving-case mass/energy drift is at most `6.1e-15`/`2.1e-15` in magnitude; all true linear residual maxima are below the `1e-8` target. The high-speed sweep is no longer a Figure gate.

For interpretation, the prior adopted 512³ figure uses pointwise `100(T_moving_aligned-T_static)/T_static [%]`; the 128-grid reconstruction speed matrix uses pulse-contrast normalization `(T_moving_aligned-T_static)/max|T_static-T0|`. Both report frame consistency rather than absolute error against an analytic evolution.
