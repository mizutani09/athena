# SQUID code-internal HD+FLD/HD ratios (comparison diagnostic)

This isolated run uses the existing one-node LTE sine setup at 64 MPI ranks,
the same 256³ grid, hydro initial state, fixed solver parameters and
1 warm-up + 10 timed steps. The code's own HD and FLD modes run in the
same allocation in HD/FLD/FLD/HD order. Only the radiation switch and
step-count limit differ in the paired input; SHA-256 hashes are stored in
every run. These ratios describe each code on this particular initial
problem. They are not interchangeable across codes, and the present FLD
evolutions fail the cross-code final-field agreement gate.

`prepare_inputs.py` produces the RAMSES `fld` flag and CASTRO
`castro.do_radiation` variants. RAMSES and CASTRO also require separate
native HD builds: the FLD-enabled RAMSES binary with `fld=false` still
reports `SOLVER=mhd, nvar=10`, while the FLD-enabled CASTRO binary aborts
if radiation is disabled. Pilots 1957099 and 1957100 are retained as
excluded diagnostics, not HD+FLD/HD ratios. MPI-AMRVAC uses a separate native HD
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
