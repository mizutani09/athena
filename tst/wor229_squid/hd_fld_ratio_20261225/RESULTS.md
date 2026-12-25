# SQUID paired configuration ratios, 2026-12-25

One node, 64 MPI ranks, 256³ global cells, same analytic initial hydro
field per code. Each independent allocation ran A/B/B/A, with one warm-up
and ten timed steps per process. The allocation ratio is the median of its
two radiation-on step times divided by the median of its two baseline step
times. The table reports the median and interpolated Q1–Q3 across five
allocations. The timer is each code's native complete-step timer, so absolute
times should not be ranked across codes.

| Code | Ratio kind | Median [Q1, Q3] | Valid allocations | Job IDs |
| --- | --- | ---: | ---: | --- |
| Athena++ | HD+FLD / HD | 10.032 [9.9995, 10.0801] | 5 | 1957102, 1957304, 1957306, 1957308, 1957310 |
| MPI-AMRVAC | HD+FLD / HD | 11.672 [11.6666, 11.6745] | 5 | 1957131, 1957305, 1957307, 1957309, 1957311 |
| CASTRO | HD+FLD / HD | 3.8585 [3.8556, 3.8934] | 5 | 1957303, 1957312, 1957313, 1957314, 1957315 |
| RAMSES | MHD+FLD / MHD | 1.1345 [1.1265, 1.1351] | 5 | 1957358, 1957359, 1957360, 1957361, 1957362 |
| PLUTO | FLD unavailable | — | 0 | — |

The RAMSES ratio has a different denominator and is not part of the
HD+FLD/HD series. The FLD-enabled RAMSES binary reports `SOLVER=mhd`
even when `fld=false`; a native `SOLVER=hydro, USE_FLD=1` build failed to
link because its `rad_force_fine` definition is only in the MHD source.
Pilot 1957302, which paired a native HD binary with the MHD+FLD binary,
is excluded. Earlier invalid pilots 1957099, 1957100, 1957103 and
1957104 remain in the raw allocation CSV with their outcomes.

CASTRO jobs 1957314 and 1957315 have all four successful slot logs but
no allocation completion marker because the shared script was overwritten
while they were ending. They are retained with
`completion_evidence=four_slot_ends` in the CSV. All other valid
allocations have the marker. The sum of recorded allocation wall times is
1.483 node-hours; this excludes unrecorded time in interrupted pilots and
build jobs, so it is not a billing total.

These ratios are problem dependent whole-step configuration ratios, not
isolated FLD-solver costs. The codes' FLD final radiation fields still fail
the cross-code agreement gate, so these measurements do not support a
cross-code FLD speed ranking. For PLUTO, present the measured HD weak
scaling alongside this separate ratio panel with PLUTO marked unavailable.
Kolb et al. (2013, A&A 559 A80, section 4.6.4) measured a 2–2.5 total/HD
ratio in a different accretion-disk strong-scaling setting. Do not multiply
the current simple-test PLUTO HD time by that literature ratio.

Recompute: run `python3 aggregate.py` on the SQUID directory, copy the
three `ratio_*.csv` files to `remote_receipts/`, run
`python3 plot_ratios.py`, then run `python3 ../crosscode_overview_20261225/build_report.py`.
Every run row records job ID, code mode, binary and input SHA-256,
source commit, step count, final time, timer scope and completion evidence.
