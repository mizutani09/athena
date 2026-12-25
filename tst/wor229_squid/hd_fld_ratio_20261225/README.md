# SQUID code-internal HD+FLD/HD ratios (comparison diagnostic)

This isolated run uses the existing one-node LTE sine setup at 64 MPI ranks,
the same 256³ grid, hydro initial state, fixed solver parameters and
1 warm-up + 10 timed steps. The code's own HD and FLD modes run in the
same allocation in HD/FLD/FLD/HD order. The paired inputs share the grid,
analytic hydro initial state and step count; physics modules and time
integrators may differ. SHA-256 hashes are stored in
every run. These ratios describe each code on this particular initial
problem. They are not interchangeable across codes, and the present FLD
evolutions fail the cross-code final-field agreement gate.

`prepare_inputs.py` produces the RAMSES `fld` flag and CASTRO
`castro.do_radiation` variants. RAMSES and CASTRO also require separate
native HD builds: the FLD-enabled RAMSES binary with `fld=false` still
reports `SOLVER=mhd, nvar=10`, while the FLD-enabled CASTRO binary aborts
if radiation is disabled. RAMSES' initial native-HD/FLD pair 1957302 used
`SOLVER=mhd` on the FLD side, so it is also excluded. An isolated
`SOLVER=hydro, USE_FLD=1` build was attempted as job 1957355, but the
source fails to link because `rad_force_fine` is defined only under the MHD
source path. We do not transplant solver internals into this benchmark.
Instead, RAMSES has a separate MHD+FLD/MHD ablation using the same MHD
binary and `fld` flag, recorded as `ramses_mhd` and never mixed with the
HD+FLD/HD series. Pilots
1957099 and 1957100 are retained as excluded diagnostics, not HD+FLD/HD
ratios. MPI-AMRVAC uses a separate native HD
physics-module build with `mod_usr_hd.t` and an HD parameter file, while
its FLD mode uses the existing isolated RHD binary. Both use the same
hydro initial field, grid, step limit, and HLL flux; the HD mode uses
the code's ordinary three-step time integrator in place of the RHD
IMEX scheme. This ratio therefore includes method and variable-count
differences, not just FLD solver work. PLUTO's FLD source is unavailable, so no
PLUTO HD+FLD/HD ratio can be measured from the public HD binary.

Athena++ is measured with its existing fixed-source HD and HD+FLD binaries
using the same 256³ grid, initial hydro field, and time window. The
historical 90-step unpaired ratio remains separate from these 10-step
within-allocation measurements.

The paired configuration ratio is a whole-step cost ratio for this test,
including differences in physics modules, variables, numerical methods, and
memory access. It is not a portable multiplier or an estimate of PLUTO FLD.
Valid cross-code FLD time comparisons remain blocked by the final-field gate
reported in the overview; these paired ratios do not bypass that gate.

For PLUTO, the fair presentation is a measured HD-only weak-scaling panel
alongside this code-internal ratio panel, where PLUTO is marked unavailable.
Kolb et al. (2013, A&A 559 A80, section 4.6.4) measured HD as 40--50%
of total time for a different accretion-disk strong-scaling setup; keep that
value as literature context only. Multiplying current SQUID PLUTO HD times
by 2--2.5 would combine different problems and is not a performance estimate.

CASTRO jobs 1957314 and 1957315 have four slot exit codes of zero, valid
native timers and final times, and all four slot end timestamps. They lack
the final `complete.txt` marker because the shared shell script was
overwritten at the end of those allocations. The aggregator records
`completion_evidence=four_slot_ends` for these valid measurements; raw
logs are retained. Do not overwrite a job script while allocations that
use it are active.
