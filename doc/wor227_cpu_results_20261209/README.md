# WOR-227 XD pilot summaries

These JSON files were generated from the independent XD job receipts with
`tst/wor227_cpu_mg/summarize_baseline.py`, `summarize_mpi_counts.py`, and
`summarize_ab.py`. The job numbers and source/binary/input hashes are recorded
in `doc/wor227_h92_cpu_reference_audit_20261209.md` and each XD job directory.

Raw receipts remain under
`/work/mizutaniks/wor227/cpu_mg_54494_20261209/runs/` and
`/work/mizutaniks/wor227/mg_iprobe_e057db2_20261209/runs/` on XD. A local
copy without build binaries is at
`/home/kosuke/simulation/athena-wor227-results-20261209/runs/`.

All A/B history files matched byte for byte in their cases. Timing took
place on the shared M-debug node and varied substantially across executions;
the reported ratios are descriptive and do not establish a general speedup.
In the 200-cycle diffusion repeat `fld_long_360213`, no other job appeared
in the node snapshots and the trial's FLD solve median was 4.6% shorter.
Mach 2/5 radiative-shock A/B tests were the first FLD-focused gate.
The `mpi_counts` file covers all MPI calls in the process, not MG alone.

`mach2_12_360233`, `mach5_6_360234`, and `mach2_200_360250` summarize the
first radiative-shock screening runs. All matched history and solver counts.
The first two did not save end-cycle HDF5 fields. Mach 5 timing was affected
by a co-scheduled job; see the audit document and each XD `node_jobs.txt`.
`mach2_200_360259_fields` and `mach5_30_360260_fields` compare end-cycle
HDF5 datasets at their stored float32 precision. The four `mach*_mpi` JSON
files count all MPI calls in the process for fixed and probe-removal binaries.
The probe-removal trial raised `MPI_Test` polling sharply in Mach 5 and was
not adopted. `mach*_36029*_mpi.json` records the separate probe-once trial;
it also raised `MPI_Test` polling and was not adopted. The next design is
`doc/wor227_fld_mg_aggregation_design_20261209.md`.

The `3d_*` JSON files summarize the later coupled 3-D HD+FLD cubic-layout
jobs. `3d_block*_mg_*.json` contains MG-only communication and all-process
PMPI counters; `3d_block*_topology_*.json` contains one-time block/peer
neighbor counts. `3d_layout_ab_360378.json` compares the matched 256³-cell
64³-block and 32³-block layouts on one node. The exact jobs, hashes and
interpretation are in `doc/wor227_3d_cubic_layout_20261209.md`. Raw receipts
are in independent directories under
`/work/mizutaniks/wor227/fld_3d_layout_20261209/` on XD and
`/home/kosuke/simulation/athena-wor227-results-20261209/fld_3d_layout_20261209/`
locally. None of the diagnostic binaries was used for the layout A/B timing.
