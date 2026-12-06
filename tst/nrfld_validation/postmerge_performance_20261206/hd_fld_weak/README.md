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

The 1/5/10/20-node production jobs are 357194–357197. All four jobs
completed successfully; the analyzer accepted **12/12** independently
launched windows after checking all rank records, hashes, placement,
fixed timestep, Newton status, true FGMRES residual and absence of
backup or special linear acceptance. Local rerun of the analyzer on
the copied raw archives reproduced XD's CSV and JSON byte for byte.

| Active nodes | MPI ranks | Median s/step (range) | Zone updates/s/rank | Efficiency | Max peak RSS MiB/rank | FGMRES / MG V-cycles per 30 timed steps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 112 | 0.9726 (0.9551–1.0126) | 269,526 | 100.00% | 904 | 300 / 300 |
| 5 | 560 | 1.0917 (1.0772–1.0994) | 240,129 | 89.09% | 969 | 300 / 300 |
| 10 | 1120 | 1.0385 (1.0195–1.0563) | 252,422 | 93.65% | 968 | 289 / 289 |
| 20 | 2240 | 1.0617 (1.0504–1.0859) | 246,910 | **91.61%** | 976 | 271 / 271 |

The efficiency is the ratio of the three-run medians of full-node
wall time per timestep at one node and the target scale. The ratio of
three-run arithmetic means at one and twenty nodes is 91.94%; the
observed cross-run range is 87.96–96.40%, not a confidence interval.
All measured steps advanced by `1e-4`. Each 30-step window used 30
Newton iterations. Across all windows the largest verified true linear
relative residual was `9.987e-9`, and the largest nonlinear maximum
was `1.172e-10`. No backup path or special linear acceptance fired.
The implicit solver accounted for median 69–71% of rank-mean timing
at the four scales.

The 20-node strict HD+FLD result (91.61%) is close to the final
MHD+FLD Figure 11 result (90.82% from three runs; 90.75% from eight
1/20-node runs). The strict HD+FLD step time is lower because the
magnetic update is absent; this is not an isolated measurement of FLD
overhead. The five-node point is slower than the ten-node point while
FGMRES work changes from 300 to 289 iterations, and network placement
also differs. Thus the efficiency is a full-workload result, not a
communication-only efficiency. The historical 80.78% nonmagnetic
result used a different experimental solver, looser linear target,
different timing window and earlier source; it is not a paired speed
comparison.

`hd_fld_runs.csv` and `hd_fld_summary.json` contain the exact
measurements and diagnostics. `hd_fld_comparison_data.csv` and
`hd_fld_comparison.{pdf,svg,png}` compare strict HD+FLD and MHD+FLD
with the Figure 11 typography and error bars. The four `raw_weak_*.tar.gz`
archives retain per-rank JSON/RSS, solver logs, Slurm allocation,
placement, job scripts and hashes. This supplement does not alter the
finalized paper Figure 11 or TeX.
