# Non-FLD LHLLD crash and fix

The original source at commit `319c9b779` crashed in the standard MHD
carbuncle test when `--flux=lhlld` was selected without `-nrmgfld`.
The debug backtrace points to `src/hydro/rsolvers/mhd/lhlld.cpp:391`, where
LHLLD wrote the `Hydro::vf` face velocity array. That array is allocated
only when `NRMGFLD_ENABLED` is true. The minimal correction guards this write
with the same condition; the FLD-enabled path keeps its original value.

The corrected debug binary completed the 769-cycle carbuncle calculation
with post-shock even/odd entropy difference `0.0133074`, below the test's
`0.05` threshold. The full five-flux standard `mhd/mhd_carbuncle` regression
passed 1/1 on source commit `c3c876b464b30b4fe3a19812e4d043cac30e33d1`
(`src/` tree `6c12005803535e0e57a4dd1e751db847fed7482f`).

The paper NR-FLD tests use the dedicated FLD Riemann solvers. This crash
affected non-FLD MHD users selecting LHLLD and does not alter the numerical
path used for the archived paper figures.
