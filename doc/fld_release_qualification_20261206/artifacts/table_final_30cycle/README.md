# Final-source table-EOS/opacity adaptive-AMR replay

Commit `f1c87418610f01895b12a520e75be204ae638193`, `src/` tree
`6c12005803535e0e57a4dd1e751db847fed7482f`, binary SHA-256
`b39b1ad48d495c5e2a00c9ec395911d3daf9f1d04b61a6f6765f7b0d3184234c`.
The effective input SHA-256 is
`ad20377421d8ca40a60ff16ae3b6d22e812b1cf48aa86e045463f7e6a381cac1`.

Reproduction command, from a suitable checkout built with the recorded
configuration and external EOS/opacity tables:

```sh
OMP_NUM_THREADS=1 mpirun --oversubscribe -np 12 bin/athena \
  -i input.used -d output
```

The calculation completed 30/30 strict Newton steps, 71 ordinary FGMRES
solves (3479 cumulative iterations), maximum true linear relative residual
`9.944695843070102e-8` against `1e-7`, maximum accepted Newton point
residual `9.78406195838232e-6` against `1e-5`, and zero nonstandard linear
accepts. `history.hst.gz` decompresses byte-for-byte identically to the
earlier plain-threshold control, and all 10 datasets in the saved final
`field.athdf` are numerically equal. The comparison and per-dataset results
are in [the final replay JSON](../../table_final_replay_results.json) and
[analysis script](../../analyze_table_replay.py).

This compact receipt includes the exact input, source and binary SHA, full
solver log, double-precision history and final 3D field. The raw restart
files and every HDF output remain at
`/home/kosuke/simulation/fld_release_table_final_src6c_20261206/output/`.
The required physical table payloads are separately governed assets, as
listed by the input and the repository's external-asset review.
