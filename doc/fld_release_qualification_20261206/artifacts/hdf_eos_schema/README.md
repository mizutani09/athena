# HDF5 EOS schema compatibility smoke checks

Source commit `c3c876b464b30b4fe3a19812e4d043cac30e33d1`, `src/` tree
`6c12005803535e0e57a4dd1e751db847fed7482f`. The four-field FLD
`shock_tube` binary SHA-256 was
`0fbdde8888081a9a060ae56a837264289af8eec36ac8b687f5ab72b804b3af14`.
It was configured with `--prob=shock_tube --coord=cartesian
--eos=general/eos_table -nrmgfld -hdf5 -mpi` and built with GNU `mpicxx -O3`.

`ideal_four_field.hdf5` was generated from the standard ideal-gas three-field
regression fixture, adding a monotone `T(e/rho,rho)` field and its fourth
ratio. `shock_four.used` is the exact effective input. A one-rank, zero-cycle
FLD initialization completed with `dt_zero_initialization` and no fatal error;
see `run_shock_four.log`. This checks table loading and FLD construction, not
time evolution of this synthetic EOS.

`ideal_three_field.hdf5` is the unmodified standard three-field fixture.
With `-nrmgfld` and `input_three.used`, the code stopped during EOS table
construction with the explicit missing-temperature diagnostic in
`run_three_expected_error.log`. The ordinary non-FLD HDF5 EOS regression
passed 1/1 on the same source commit using `--ccmd=mpicxx` for this host's
parallel-HDF5 installation.

The first three HDF5 fields remain compatible with legacy hydro tables.
FLD requires the fourth temperature field. A historical fifth HDF5
`dlnT_dlnEgas` field is ignored because the current Jacobian differentiates
the temperature interpolant directly; the fifth table slot has entropy
semantics in the current EOS interface.
For backward compatibility, `ideal_five_field.hdf5` adds the historical
fifth dataset and ratio to the four-field fixture. `shock_five.used` and
`run_five.log` show that the final-source FLD binary also initializes this
five-field file successfully at zero cycles. The current loader consumes
the first four thermodynamic fields and ignores the redundant fifth one.

An exploratory one-cycle run of the generic Athena++ `shock_tube` PGen with
the synthetic four-field table is also retained. This PGen reports
`[NRFLD_INTERFACE_MODE] path=legacy selection=unvalidated_problem`, so it is
not a qualified FLD evolution test. At its original CFL 0.8, FGMRES with
Jacobi preconditioning stopped at relative residual 0.795 after 200
iterations; CFL 0.02 also stopped at 0.801. CFL 0.001 completed one physical
cycle but entered the initial Newton tolerance without a linear solve. See
the three `exploratory_generic_shock_*.log` files. These observations do not
establish a defect in the HDF5 loader or qualify dynamic FLD with this
synthetic table. The qualified adaptive table-EOS/opacity evolution uses its
recorded physical tables and dedicated FLD PGen.
