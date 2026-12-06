# Strict HD+FLD weak scaling on final paper source

This supplement measures nonmagnetic HD+FLD with the same periodic
repeated-unit-cell input and timing method as final Figure 11. It is a
direct answer to the earlier 80.78% HD+FLD result, which used an
experimental FMG predictor, MG 2+2 and `1e-5` inner target. The new
build uses the fixed paper source commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, double precision,
release optimization, `hllc_fld`, and native Newton–FGMRES+MG with
true linear and nonlinear targets of `1e-8`. The source code and
defaults are unchanged. The build's `--flux=hllc` option is mapped
by the source configure script to `hllc_fld` when `-nrmgfld` is set;
the saved executable configuration verifies this.

`build_hd_fld_pilot.sbatch` built the isolated binary and ran a
one-rank, four-step pilot in job 357192. Job 357191 was rejected at
configure time because `hllc_fld` is an internal solver name, not a
user-facing configure option. This failed configuration performed no
calculation and contributes no measurement. The valid pilot converged
with `1e-8` residual targets, and its peak rank RSS was 695780 KiB.
The independent output-enabled job 357193 produced finite and positive
gas/radiation fields; `validation_fields.json` reports mass drift
`3.07e-15` and gas plus radiation energy drift `-1.93e-10` after four
steps. Its HDF5 output is outside the performance timing window.

The production script uses 112 ranks per active XD2000 node, 64³ cells
per rank, 1/5/10/20 active nodes and three independent launches per
scale. A one-active-node job reserves two exclusive nodes to match
the hardware sharing policy of the other measurements. The grid is
448×256×(256×nodes), on a domain 7×4×(4×nodes), preserving cell
width and local physical state. Each run advances one warm-up plus
30 timed steps at fixed `dt=1e-4`; startup, warm-up and output I/O
are excluded from the timed window. The script records all-rank timing,
RSS, solver status, host placement, Slurm allocation, input and binary
SHA-256 hashes. `analyze_hd_fld.py` accepts only completed runs with
all rank records and passing true linear/nonlinear convergence checks.

The 1/5/10/20-node production jobs are 357194–357197. Their results
will be reported only after all-rank and field checks pass. This
supplement does not alter the finalized paper Figure 11 or TeX.
