# WOR-224 WENO-MZ integration audit

## Source and scope

- Publication baseline: `54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src/` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`.
- Candidate source: `ab8b4fb244f2aa253872b7ded6ec707f6ab9d46e`, `src/` tree `496ec9e92483946e26b319bac72d81449b4a1792`. This audit branch adds reproducibility and report files only; it does not change the interpolation formula, solver, or default.
- The baseline-to-candidate source diff is confined to eight reconstruction/mesh files. Most of it imports upstream Athena++ `053bc738d` fast PPM and WENO code; the WENO-MZ dispatch was added in `ab8b4fb2`. The copied WENO-MZ *formula* matches upstream. Six scalar-loop bounds in `weno.cpp` were changed from `n<nu` to `n<=nu`, where `nu=GetDim4()-1`; otherwise the last scalar channel would be skipped. This is essential for the explicit FLD face-state vector.
- The scalar-loop correction also affects the optional WENO-Z path. In FLD, the three channels are `Er`, `lambda`, and `ARAD`; the old WENO-Z scalar overload omitted `ARAD` on interior faces. Fixed-closure pulse runs may conceal this because the closure is constant. Variable-limiter WENO-Z results from the earlier experimental overlay should therefore not be assumed bitwise unchanged; this is an intended correction, not a change to the publication baseline's PLM/PPM/default paths.

## Method and dispatch

The five cell averages `q[i-2:i+2]` reconstruct both faces of cell `i`. The WENO-MZ nonlinear weights follow Wang, Zhao & Yuan (2024), *International Journal for Numerical Methods in Fluids* **96**, 1631–1652, doi:10.1002/fld.5314, Eqs. (23), (26)–(28): `tau5=|beta0-beta2|`, `B4=(q[i-1]-2q[i]+q[i+1])²/12`, `eta=[tau5/(max(beta0,beta2)+epsilon)]^4`, `epsilon=1e-40`, `q=1`, and ideal weights `(0.1,0.6,0.3)`. The implementation is dimension by dimension and reconstructs primitive hydro variables. It does not perform characteristic projection; `xorder=3c` is a separate, unchanged PPM selection.

The cited article analyzes a finite-difference numerical-flux WENO construction. Here its nonlinear weights are applied to the existing Athena++ finite-volume *primitive cell-average to face-state* reconstruction. The spatial reconstruction uses five cells, but the full RK2 pulse calculation should not be described as a fifth-order space-time method.

`time/xorder=wenomz` is parsed as order 3. `PiecewiseParabolicX{1,2,3}` dispatches hydro/MHD to `WENOMZX{1,2,3}` and the scalar overload used by explicit FLD to the same five-point kernel. The primitive MHD path reconstructs transverse cell-centered `B`; the longitudinal face field and CT update remain the usual Athena++ path. FLD reconstructs `Er`, limiter, and closure factor in its compact face state, with block-edge closure values overwritten by matched adjacent-cell averages. The implicit Schur/Newton operator is unchanged. Passive scalars, CR and transport radiation share the scalar overload but are outside the qualified pulse/MHD/FLD matrix here.

WENO-MZ requires `NGHOST>=3`. Athena++ refinement itself requires **even** `NGHOST`, so SMR/AMR must be built with `--nghost=4` or larger even value. An intentionally attempted `--nghost=3` SMR run stopped in the existing mesh-refinement configuration check; rebuilding with 4 passed. The candidate already guards against non-Cartesian and nonuniform mesh generation. Periodic block boundaries, fixed SMR and an actual AMR de-refinement have been exercised. Other physical boundary flags are still to be checked.

WENO-MZ weights do not prove positivity. Hydro/MHD reconstructed primitive states pass through EOS density/pressure floors. Explicit FLD cell-centered `Er` is checked before reconstruction, and the FLD HLLC flux clamps reconstructed `Er` to `TINY_NUMBER`. These safeguards do not establish a positivity theorem for all strong shocks or every scalar channel. RK2 and RK3 use the same reconstruction dispatch; the RK integrator does not alter its formula.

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
2. Full 128×8×8 four-method RK2 speed matrix from one candidate binary. `prepare_pulse_matrix.py`, `run_pulse_matrix.py`, and `analyze_pulse_matrix.py` materialize, run and analyze the cases. The raw root is `pulse_matrix_full`.
3. XD 512³, 32³ blocks, 20 nodes and 2048 ranks: same-binary PLM/WENO-MZ pilot before production. Existing WOR-211 measured 28,620/29,421 cycles for static/moving pulse and 767–774 MiB peak per rank. The existing source took one restart per case. The pilot is queued as job 361868. It reuses the already-built optimized double-precision MPI/HDF5 binary from the exact `ab8b4fb2` source, SHA-256 `fef2d02bcd17d0e59e9ff11ca7bea0c3128b22901e39a759b8644234cdbc98c9`. Duplicate build jobs 361856/361860 were canceled before execution. `xd_512_production_stage.sbatch` is prepared but must not be submitted before pilot acceptance. No 512³ production result is claimed at this stage.

The 16 matched 128×8×8 inputs are stored in `inputs128/`; the four 512³ inputs in `inputs512/`. Their physical setup was copied from the earlier accepted pulse tests, with only the reconstruction selector and run identifier changed as appropriate. The unmodified candidate source archive is SHA-256 `76f35d6da450e1564faf18c8f9466f6a6646ee47fc2babf5d20804d1a0ebccb8`.

Early 128-matrix check (not the final 16-case result): PLM, PPM (3f), and WENO-MZ static controls have reached code time `906.75278` in 7158, 7162, and 7159 cycles. Their relative mass drifts are `-3.34e-15`, `-4.32e-15`, and `-4.71e-15`, and total-energy drifts are `-2.69e-15`, `-1.68e-16`, and `-2.86e-15`, respectively. All saved thermodynamic fields are positive, all accepted Newton states pass the parser, and maximal true linear residuals are below `4.6e-9` versus the configured `1e-8` target. These metrics were recomputed with the same `analyze_matrix.load_case` used in the final analysis.

For interpretation, the prior adopted 512³ figure uses pointwise `100(T_moving_aligned-T_static)/T_static [%]`; the 128-grid reconstruction speed matrix uses pulse-contrast normalization `(T_moving_aligned-T_static)/max|T_static-T0|`. Both report frame consistency rather than absolute error against an analytic evolution.
