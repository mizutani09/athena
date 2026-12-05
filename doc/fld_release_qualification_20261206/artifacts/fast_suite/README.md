# Fast NR-FLD validation suite receipts

The 12-case `--tier fast --max-cores 4` suite completed with 11 scientific
passes and one known resolution-only accuracy gap. The sole gap is Mach 5's
N64 gas-temperature spike: its 93.75 cm cell width gives 20.0% peak error
and 2.54% spike-amplitude recovery against the semi-analytic point profile.
Both Mach 2 and Mach 5 jobs completed; Mach 5's bulk profile L1 values are
0.29–1.37%. The archived higher-resolution shock evidence remains the
appropriate physics validation.

`suite.json` records the 12 statuses and the recovery journal. The
`receipts.tar.gz` archive contains 256 small files: per-case summaries and
manifests, effective inputs, full run logs, resources and analysis CSVs. It
omits raw HDF fields, executables and copied build source; those remain in
the local suite directory
`/home/kosuke/simulation/fld_release_full_validation_20261206/final_source/`.
Regenerate the archive with [the packaging script](../../pack_fast_suite.py).

The suite began before the last HDF5 EOS loader compatibility edit. Cases
resumed after that edit built from final source; preceding isolated builds
used the same double-precision FLD operator with the older loader. Their
source and binary hashes are in their individual manifests. The table-EOS
adaptive AMR, closed-box and thermal-wave controls have separate exact
final-source receipts in this release report.

The first suite invocation exposed three verifier faults: preliminary
rejected Newton trials were counted as physical steps, a `/proc` sampling
race abandoned monitored child jobs, and static equilibrium tried to reuse
an unfinished build. The corrected rerun recovered completed children and
rebuilt static equilibrium. These were harness failures; the corresponding
physics jobs and final scientific assessments are in the archive. The
`failed_attempts/` local directory retains the original reports for audit.
