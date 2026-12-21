# WOR-231: table EOS temperature precision at the second-core continuation

The guarded production run stopped after accepted cycle 21630 because the
ordinary Newton maximum norm could not stay below `1e-5`. The failing dense
core cell had `egas=3.478440934941960e18` code units and a binary64 ULP of
512. Raising `egas` by one ULP changed `TempFromRhoEg` by
`1.182343112304807e-10 K`, moving `a*T^4-Er` from `-0.006103515625` to
`+0.000213623046875`. The implicit exchange coefficient magnified this table
evaluation jump into a raw gas residual of order `1e-5`. The local equation
has no continuously representable temperature between those two states.

## Source and provenance

- Parent local commit: `ba43239f700f264273509fc0c512d608b58ee9da`.
- The NRFLD interface-moment loop update in this branch reproduces the
  already-used production binary source
  `opacity_gate/wor231_wor216_guard_ready_source_20261217`; it is independent
  of the EOS change.
- The sole new numerical change evaluates `TempFromRhoEg` table coordinates,
  bilinear weights, and `pow10` in `long double` before returning `Real`.
  Table values, units, domain, and public API are unchanged.
- Candidate EOS source SHA256:
  `8bb0e73524aaf57fd9836a41b03c67bfdd12fa06cca3859d392136c255e577b6`.
- XD candidate binary SHA256:
  `d62197986213cb9a602501564ee5303ed7f2f79e5d6930218c9309383711f3a9`.
- Production binary SHA256:
  `debfd188cf95e8bb067e245daec5c3b425a26827adb9c488ce38347fb206ab97`.
- Accepted production c21630 restart SHA256:
  `1d99db6a20d863007a64d9f806fb0745e58749393f68f6d3f0bdd39062de6bf4`.
- Initial input `input_guard_c0.in` SHA256:
  `d89f200a5fd39536223a4711f7a7ed06617374ad4d88108fc178fbb2df88f27f`.
- EOS table `tomida_extended_nested.tab` SHA256:
  `a76f1e2a9e1dba2b7f99e047c5ac4d36d36169bd6501985ca4eb5b757728c329`.
- Opacity table `semenov_optab_extended_rho_m1p2.h5` SHA256:
  `d92fc783ad12b89fa602fbbcb1e86243e63a2a728f661e39535fa633705da377`.

All XD runs below used independent outputs under
`/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/guard_from_c0_20261217/`.
They used two M-test-a nodes and 64 MPI ranks, `CFL=0.3`, the original
Newton target and backup gate (`1e-5`), and the guarded quadratic interface.
No production source, restart, job or main branch was modified.

| Job | Source/input | Result | Newton backup | End state and checks |
| --- | --- | --- | --- | --- |
| 369546 | Candidate, production c21630 restart, 40 cycles | PASS, c21670, 10m21s | 0; 41 converged records, max final norm `6.8812e-6` | `rho_max=2.38296411e-3 g/cm3`, `Tmax=15102.56 K`, Jeans min `30.2503`, Poisson defect/source `3.9166e-13`, accepted Tmin `13.99751447 K`, opacity counters 0, gas mass relative change `1.002e-9`; Slurm step MaxRSS `40853612 KiB` |
| 369548 | Candidate, c21670 restart from 369546, 20 cycles | PASS, c21690, 5m36s | 0; 21 converged records, max final norm `8.1233e-6` | `rho_max=3.14650985e-3 g/cm3`, `Tmax=16833.62 K`, Jeans min `27.7635`, Poisson defect/source `3.4187e-13`, accepted Tmin `13.99751444 K`, opacity counters 0, gas mass relative change `4.082e-10`; Slurm step MaxRSS `38684684 KiB` |
| 369550 | Original binary, initial input, 5 cycles | PASS, c5, 10s | 0 | opacity counters 0 |
| 369551 | Candidate binary, identical initial input, 5 cycles | PASS, c5, 9s | 0 | opacity counters 0 |
| 369552 | Candidate, c21690 restart from 369548, `mesh/numlevel=22`, 40 cycles | PASS, c21730, 9m50s | 0; 40 converged trials, max final norm `7.5938e-6` | `rho_max=4.37510218e-3 g/cm3`, `Tmax=19012.06 K`, Jeans min `32.0695`, Poisson defect/source `5.2502e-13`, accepted Tmin `13.99751440 K`, opacity counters 0, gas mass relative change `6.038e-10`; Slurm step MaxRSS `48349728 KiB` |
| 369579 | Candidate, c21730 restart from 369552, `mesh/numlevel=23`, 100 cycles, one Athena process | PASS, c21830, 22m02s | 0; 100 converged trials, max final norm `9.9255e-6` | `rho_max=8.49693744e-3 g/cm3`, `Tmax=24018.18 K`, minimum Jeans over 101 samples `32.0012`, accepted Tmin `13.99751434 K`, opacity counters 0, gas mass relative change `1.315e-9`; Slurm step MaxRSS `39973708 KiB` |

In the initial pair, the maximum relative differences over stored samples were
`7.634e-13` in peak density, `2.429e-10` in peak temperature, and
`4.44e-16` in gas mass. Both had five converged Newton records and three
zero-dt initialization records. Across the 40 late samples, the candidate and
the independent nearest-root-plus-diagnostic-gate reference differed by at
most `2.465e-14` in peak density, `3.442e-14` in peak temperature, and
`4.44e-16` in gas mass at matched physical times. The candidate uses the
original strict gate and never enters its backup path.

The c21690→21730 test used completed c21690 restart SHA256
`48db9c702eb894d084cf4fc5d633fe6f1932ac34895716f40db2190594c89c07`.
Its completed c21730 restart SHA256 is
`9cd7422ddca5b04a83544e6c35ab1d5439cf98bdbf5a5eb4d92df345b68963ac`.
The HDF at the accepted endpoint was independently audited. The three
successive late tests cover 100 cycles from the original protected c21630
restart without a Newton backup. This is a local continuation test, not a
long-duration production collapse or a proof of convergence at later density.

Job 369579 started from c21730 restart SHA256
`9cd7422ddca5b04a83544e6c35ab1d5439cf98bdbf5a5eb4d92df345b68963ac`.
The completed c21830 restart SHA256 is
`a6681bf1d182d1f0df6078fea119c863de0db4c6431f08f6a54d1ef8911fe191`.
Its most recent stored HDF is **c21825**, five cycles before the final restart;
the independent Poisson defect/source ratio on that HDF is `4.4470e-13`.
Endpoint c21830 density, temperature, Jeans and mass above come from the HST,
not the c21825 HDF. The MG driver emitted slow-convergence warnings, but its
reported final gravity defects were approximately `1e-13`; the independently
audited c21825 Poisson defect remains small. The complete source-to-endpoint
candidate continuation now spans 200 cycles from the original c21630 restart.

## c21867 stopping point

Job 369677 attempted c21830→21930 with `mesh/numlevel=24`, 100-cycle target,
the same candidate binary, and no solver-setting changes. It accepted through
c21866 then failed at c21867 stage 0 after 6m20s. The NR reason was
`stagnation`: final gas max norm `2.99791e-6` was below the strict `1e-5`
target, but the total-energy max norm remained `0.999553` with total L2
`1.87527e-12`. This is a different failure mode from the c21631 dense-core
gas residual. The last accepted HST at c21866 has rho_max
`1.04661653e-2 g/cm3`, Tmax `25822.30 K`, Jeans `32.2297`, and gas mass
relative drift `1.875e-10` over the attempted segment. A completed c21850
checkpoint is preserved, SHA256
`166bf68aaeebcb88e31ffbcb7dbad9399ab42135fefe9229f0a847ca78c4f2e2`.
No state at c21867 was accepted.

An isolated test from that c21850 checkpoint, job 369704, enabled the existing
`nrfld/backward_error_convergence=true` setting and otherwise kept the same
binary/CFL/AMR settings. It again failed at c21867 stage 0 (7 Newton
iterations). The gas max norm dropped to `3.63782e-15`, but total-energy max
norm remained `0.541731` while total L2 was `1.06513e-12`. Thus this switch
does not solve the new stall. Its last accepted state is not proposed as a
continuation point. Cell-level total-energy residual diagnostics are needed
before modifying the solver or restarting the long calculation.

An independent logging-only instrumented reproduction, job 369747, located
the maximum total-energy residual cell at c21867: rank 55, gid 7211,
AMR level 23, `(x,y,z)=(0.00277162,0.00241399,0.01081824) AU`, cell width
`0.000178814 AU`, with a coarser neighbor on its `+y` face. At the final
**unaccepted** Newton trial this cell had normalized total defect `0.999553`,
`rho=1.1255e-4 g/cm3`, gas energy `6.5815e16` code units (old `2.9365e13`),
and radiation energy at the `1e-20` code floor (old `1.0477e10`). The
interfacial location and drastic trial-state exchange require term-by-term
flux/source and floor-clipping diagnosis; they do not establish a cause yet.
Switching off tangential reconstruction from c21850 in independent job 369749
also failed at c21867 with final total max `0.999553`. Tangential
reconstruction alone is not a sufficient explanation or workaround.

The agreed endpoint is the first accepted state with peak density above
`1e-2 g/cm3`, at restart cycle **21859**. A short, isolated replay of the
protected c21850 checkpoint to c21859 (M-test-a job 369771) completed in
3m32s: nine ordinary Newton convergences, zero backup, maximum final NR
max norm `9.13324e-6`, opacity-domain counters zero, accepted Tmin
`13.99751433 K`, Jeans minimum `32.2297`. The final HST reports
`rho_max=1.0026743407e-2 g/cm3`, `Tmax=25437.24 K`. Completed restart
SHA256 `d32c1a601b6a4f70bef66a603151b730869d906d946fa13b284856778b8d586a`;
endpoint HDF SHA256
`547788917e5f9efd83b74350bb0da1bb884c103f5f254a7e7fb793657e83af78`.
Independent endpoint Poisson defect/source RMS is `4.11716e-13`.
The complete run summary and c21859 radial profile are under local
`/home/kosuke/simulation/test/wor231_gravity_restart_20261218/summary_20261222/`.
No later continuation is part of this accepted target result.

The c21850 HDF has peak density `9.53236e-3 g/cm3` and peak temperature
`24994.53 K`, with an inner dense/hot region and stronger infall outside.
Its independent Poisson defect/source RMS is `4.17125e-13`. The radial plot
and CSV are in the local `c21867_structure/` report directory. This is a
second-core **formation candidate**, requiring 3D shock and time-persistence
checks before a definitive claim. The old runner's `0.04 g/cm3` and `40000 K`
marker is a conservative output trigger, not a physical onset definition.

The extended-precision effect depends on `long double` having more mantissa
bits than `Real`, as on the tested XD x86 toolchain. This is a focused
regression for the guarded collapse input, including cold ambient gas and the
hot dense core; wider EOS table applications still need their usual regression
before integration. No long production collapse continuation was launched.
