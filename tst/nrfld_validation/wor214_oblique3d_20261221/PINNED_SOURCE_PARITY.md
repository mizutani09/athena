# Paper-fixed source parity check

The inherited WOR-214 RK2 branch differs from paper-fixed commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d` in `src/fld/fld.cpp` by one
extra `stage_diagnostics` guard allowance for a different problem generator.
It does not change the RMHD equations or defaults and is disabled in this test.
No production solver file was edited for this task.

To check rather than assume equivalence, a separate detached worktree at the
paper-fixed commit was configured with the **identical**
`nrfld_narechania_oblique3d.cpp` (SHA-256
`db55cf363bde6a330bea97d7d57b0196c984bfc55fa2700795c56ca801935b70`).
Both local GNU/MPI/HDF5 builds used the same configure flags and produced the
**identical binary SHA-256**:
`7ab30f47c6989f66fbd331d23a68635a02025552c6d36e0eb0727a6887528961`.

The paired rectangular strong-fast N1=48, CFL=0.2 run used the same input.
The entire `.hst` file is byte-identical. Both `prim` and `B` arrays in initial
and final HDF are elementwise bitwise identical (maximum absolute difference
zero). HDF container SHA differs due to file metadata and is not used as the
array equality criterion.

Pinned worktree: `/home/kosuke/simulation/athena_wor214_obl3d_pinned_check_20261221`.
Paired output: `/home/kosuke/simulation/wor214_oblique3d_pinned_check_20261221`.
XD production run binary (Intel toolchain) SHA-256:
`4e2c4e844ac463d3ca813aa6312b46549b5e32c73e1ea43449ebead393d4d539`.
Its verification PGen has the same SHA as above.
