# WOR-216 fully three-dimensional Fourier diffusion extension

Verification-only extension of the fixed-source near-30-degree matrix. Every
mode has nonzero x, y, and z components. For each primary axis, the two
transverse axes have periodic length 1.75 and signed integer Fourier number
±1. The primary length and Fourier number are 1. The physical angle from the
primary axis is `atan(sqrt(2)*4/7) = 38.942441°`.

The twelve directions comprise three primary axes and four transverse sign
pairs. For each direction, run one uniform control and three slab normals
with tangential reconstruction on/off: `12 * (1+3*2) = 84` conditions per full
root resolution. The prior 15 planar directions remain a separate comparison.

Source arithmetic and defaults are unchanged. Run metadata retains each
input SHA, binary SHA, exact src tree, environment switches, solver logs, and
output. This extension uses the same `run_rotation.py` and analytic BE
cell-average reference as the planar study.

XD N=64 uniform control with 16 MPI ranks hit the Intel MPI tag limit because
the uniform mesh has more local MeshBlocks than the SMR mesh. Those failed
attempts have no numerical result and are retained as raw provenance. Uniform
controls are rerun at 32 ranks with the same input and binary. Numerical
comparisons do not use wall-clock time across these rank counts.

The complete N=32/64 matrix has 168 unique final-time results. One N=128
SMR-on primary-normal direction was also completed with block side 16 and is
kept under `n128_representative/`, separate from the 168-case matrix. Its
32→64→128 L1 trend is plotted in `results/volume_representative_n128.pdf`.
Run `finalize_n128_representative.sh` after the 168-case matrix analysis to
regenerate this result and the standalone HTML handoff.
