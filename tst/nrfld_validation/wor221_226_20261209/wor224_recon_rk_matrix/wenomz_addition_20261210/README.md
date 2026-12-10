# WOR-224 isolated WENO-MZ pulse comparison

This branch exposes the already present `WENOMZ` reconstruction functions as
`time/xorder=wenomz` and routes both hydro and explicit FLD scalar face states
through them. The WENO-MZ formula is unchanged. The publication solver and its
defaults are unchanged. The option is limited to uniform Cartesian grids,
matching the existing WENO-Z comparison guard.

`prepare_inputs.py` changes only `time/xorder` and `job/problem_id` in the
existing WENO-Z inputs, for static/moving frames and RK2/RK3. The matched
128×8×8, 8³ MeshBlock pulse uses the original end time 906.75278 code units.
The prior ten profile series are reused. The new WENO-MZ cases will be added
to the same six-panel aligned moving-minus-static figure.

The local double precision MPI pilot compiled with
`--prob=nrfld_advect_radiation_pulse -nrmgfld -hdf5 -h5double -mpi
--nghost=3 --cflag=-O3`. A 20-step static pilot reached cycle 20, had finite
outputs, converged Newton/FGMRES solves and peak RSS 109,712 KiB. Full XD
results and hashes are documented below once complete.
