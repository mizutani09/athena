# WOR-216: conservative direct fine-face derivative trial (2026-12-12)

## Status and provenance

**Experimental only; do not merge into the publication solver.** Isolated branch `codex/wor216-direct-face-20261212`, source commit `f97ca7d94db69fee47ae5aec67e5a7f080590540`, `src` tree `bbd3938f223fecc9cb753dbf1e96811da6bb7589`. XD binary SHA-256 `71df15ccd5c2c5a0e3bac78ee8968fdd14a01e5450f8411383bc3433a38dfb22`; `mpicxx -O3 -std=c++11`, double precision, NGHOST=2, 32 MPI ranks on one shared M-debug/M-test-a node. The publication commit `54494e9e`, defaults, and manuscript were not changed.

Slurm jobs: 363003 (one-step Jv/flux pilot), 363005 (matched 12-step comparison), 363013 (post-Schur sweep), 363014 (two extra timing repetitions), 363015 (MG sweep), 363016 (box x/y/z face test). Every job completed with Slurm exit 0; the deliberately tested MG 0/0 configurations inside job 363015 failed to converge and are identified separately. Each run has `status.txt`, `input.used`, SHA and logs. Source/input/job scripts, regenerated CSV and figures are in this folder; raw HDF/logs are under `/home/kosuke/simulation/wor216_direct_*`.

## Direct-face formulation and safeguards

For fine-cell width `h`, two tangentially aligned coarse cell averages `C0,C1` and two fine cell averages `F0,F1` give

`h ∂n Er|face = -(23/30) C0 + (1/15) C1 + (37/60) F0 + (1/12) F1`.

This reproduces constant through cubic polynomials in the normal direction. The implementation is enabled only with `ATHENA_WOR216_DIRECT_FACE=1`. It maps the direct derivative into an equivalent fine ghost so the existing face coefficient, physical residual, and matrix-free Jacobian action all use the same flux. The coarse row gets the area average of four fine subfaces. The mapping is algebraically checked in `test_direct_face_stencil_20261212.py` and does not allocate new persistent arrays. It is not simply a new interpolation weight applied to the old coarse flux.

Pilot: frozen-coefficient global Jv finite-difference mismatch at the coarse/fine region was `9.43e-13` (constant opacity, epsilon `1e-4`); one-step Newton/FGMRES converged with true relative linear residual `8.06e-11`. Solver-recorded common fluxes paired across 98 x-normal block faces with maximum relative mismatch `1.79e-14`. The `closure=refreshed` diagnostic is a hypothetical coefficient-derivative comparison, not production Newton Jv, and is not interpreted as an operator failure.

## Accuracy and convergence: 12 fixed steps

The same 3D oblique high-R radiation-only test used variable LP limiter, root N32/finest N64 x-slab, 32 ranks, `dt=2.5e-8` to `t=3e-7`, Newton/FGMRES tolerance `1e-10`, and `post_schur_smooth=0` for all four matched methods. Errors compare cell averages with saved uniform N128 numerical controls; they are not exact-solution errors.

| Problem | Method | Global Er L1 | Newton | FGMRES |
|---|---|---:|---:|---:|
| constant opacity | Current | 3.009573e-5 | 12 | 64 |
| constant opacity | Cell-average Π | 8.267640e-6 | 12 | 53 |
| constant opacity | Cubic ghost | **7.569564e-6** | 12 | 48 |
| constant opacity | Direct face | 7.597932e-6 | 12 | 48 |
| smooth 10× opacity | Current | 4.234969e-5 | 12 | 48 |
| smooth 10× opacity | Cell-average Π | **3.682398e-5** | 12 | 36 |
| smooth 10× opacity | Cubic ghost | 3.742217e-5 | 12 | 36 |
| smooth 10× opacity | Direct face | 3.761507e-5 | 12 | 36 |

The direct-face L1 is 0.375% *higher* than cubic ghost for constant opacity and 0.515% higher for variable opacity. These small differences are below the scale of the uniform N64→N128 reference change, so do not establish a robust ranking; they do establish **no useful global advantage** for direct face in these tests. All 10 matched runs converged 12/12 steps, saved Er>0, no retries, and true linear relative residual below `1e-10`.

The 12-step box-shaped fixed-refinement control (job 363016) also converged: direct-face global L1 `8.484204e-6` versus existing cubic `8.474631e-6`; Newton/FGMRES `12/60`; radiation energy drift `1.60e-15`. Across x/y/z normals, 504 coarse/fine block-face pairs over 12 cycles cancel with maximum relative mismatch `6.73e-14`. This is an aligned fixed-box test, not dynamic regrid or arbitrary corner proof.

## Work and elapsed time

The default multilevel `post_schur_smooth=16` adds Jacobi sweeps **after** the FGMRES correction. For the direct-face method, `post=0` gives Newton/FGMRES `12/48` (constant opacity) and `12/36` (10× opacity). Even `post=1` raises these to `26/118` and `24/84`; `post=16` gives `36/168` and `24/84`. Thus the total FGMRES increase is caused by extra Newton solves, not worse FGMRES convergence per solve. With `post=0`, all 12 steps still satisfy the original tolerance; changing post sweeps from 0 to 1/2/4/8 changes the final Er field by at most `3.04e-10` in the tested smooth cases. The physical solution L1 ordering is unchanged. **No production default change is proposed on these tests alone.**

On the shared M-test-a node, three repetitions with reversed method order and identical 12-step inputs gave elapsed seconds including MPI startup and HDF output:

| Problem | Current | Cell-average Π | Cubic ghost | Direct face |
|---|---:|---:|---:|---:|
| constant opacity, median (range) | 13.11 (13.11–13.13) | 13.62 (12.24–13.91) | 13.11 (12.84–13.22) | 12.89 (11.67–14.62) |
| 10× opacity, median (range) | 12.29 (11.81–12.60) | 12.69 (12.53–12.80) | 12.04 (11.79–12.72) | 12.17 (11.17–12.41) |

The overlapping ranges give **no convincing direct-face speed advantage**. These are diagnostic elapsed times on shared test hardware, not publication performance data. `/usr/bin/time` MaxRSS measures the MPI launcher here and is not peak RSS per rank; it is deliberately excluded from the comparison.

Reducing MG pre/post smoothing from 2/2 to 1/1 with direct face and `post=0` still converges but increases FGMRES totals `48→72` (constant) and `36→48` (10×). MG 0/0 reached 200 FGMRES iterations in the first step with true relative residual `0.254` and `0.684`, respectively, and failed. The failure runs are archived and are not counted as valid performance measurements. One 1/1 run per problem is insufficient to claim a reliable time reduction.

## Decision

The local oracle's lower initial face-flux error did not translate into lower global time-evolved error. A better pointwise face stencil can change cancellation and error propagation; the coarse portion of the domain and lagged nonlinear coefficient also matter. The direct-face proposal is **not recommended for production** on present evidence. A coefficient-aware conservative transmissibility is a separate operator design for strong opacity variation, and would need independent residual/Jv/MG checks. Post-Schur correction smoothing should be studied for consistency with any high-order physical face operator before modifying its production behavior. Matter coupling, sharp fronts/positivity, dynamic regrid, and larger AMR topologies remain untested for this direct-face trial.

Related sources: [Pernice & Philip (2006)](https://doi.org/10.1137/040609069), [Philip et al. (2013)](https://arxiv.org/abs/1302.6303), [Feng et al. (2018)](https://doi.org/10.1016/j.jcp.2017.09.065), [Chang & Yuan (2009)](https://doi.org/10.1016/j.cma.2009.01.023).
