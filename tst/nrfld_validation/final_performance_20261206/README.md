# Final-source FLD paper performance artifacts

The immutable benchmark source is commit
`c1601bde19c4589ff4ab406f324e75686f24ef56` in `mizutani09/athena`;
`src/` has tree `6c12005803535e0e57a4dd1e751db847fed7482f`.
This directory contains inputs, job scripts, measurements and reporting
artifacts only. See `METHODS_AND_PROVENANCE.md` for hashes, hardware,
literature and legacy-result distinctions.

| Artifact | Purpose |
| :--- | :--- |
| `TECHNICAL_REPORT.md` | Conditions, results, numerical gates and interpretation |
| `MANUSCRIPT_TEXT.md` | Section 4 and Figure 11 English drafts, Abstract/Summary values |
| `OPTIMIZATION_AUDIT.md` | Measured bottleneck and code-free follow-up assessment |
| `RESUME_AFTER_SLURM.md` | Completed XD job status and future source-fix guidance |
| `figure11_final.{svg,pdf,png}` | Publication-style plot of validated complete groups |
| `figure11_runs.csv`, `figure11_summary.json` | Individual runs and three-repeat summaries |
| `table1_ideal_runs.csv`, `table1_ideal_summary.json` | Final-source ideal-gas matched control; **not** the requested table-EOS Table 1 |
| `table1_table_runs.csv`, `table1_table_summary.json` | Validated final-solver table-EOS/opacity Table 1 data, three repeats per size |
| `COST_RATIO_DIAGNOSIS.md` | Controlled old/final ideal-gas regression diagnosis and disposable flag probes |
| `ideal_old_final_ab_summary.json`, `ideal_old_final_initial_field_validation.json` | Same-input, same-node three-repeat old/final comparison and exact initial fields |
| `analyze_ideal_diagnosis.py`, `diagnose_ideal_smoother.sbatch` | A/B validation and XD reproducer |
| `instrument_final_ideal_solver.py`, `run_{final,old}_ideal_instrument.sbatch` | Function-level timed build copies and job scripts |
| `force_legacy_{guard,series,both}_diagnostic.py`, `run_final_ideal_{guard,series,both}_probe.sbatch` | Disposable legacy-mode predicate-isolation probes |
| `analyze_ideal_profiles.py`, `ideal_profile_summary.json` | Revalidated function timers, iteration counts, residuals and archive hashes for all five profile/probe cases |
| `TABLE_EOS_OVERLAY_PROVENANCE.md` | Fixed-solver plus historical PGen-only overlay, table assets, build and pilot audit |
| `build_table_overlay_pilot.sbatch`, `run_matched_table_overlay.sbatch` | Table-EOS/opacity build, pilot and exclusive-node matched reproducer |
| `table_overlay_initial_state_validation.json`, `table_overlay_build_pilots_356911_356912.tar.gz` | Exact initial-field comparison and build/pilot logs |
| `raw_matched_table_356917.tar.gz` | Complete table-EOS matched production logs, rank timing, residuals, RSS and allocation |
| `athinput.weak64` | Weak and ideal-gas matched input; launch scripts provide mesh and run-length overrides |
| `run_manifest.json`, `generate_run_manifest.py` | Per-run source, input, binary, build, Slurm and command-override index |
| `run_weak.sbatch`, `run_matched_ideal.sbatch` | XD2000 Slurm reproducers |
| `analyze_weak.py`, `analyze_matched_ideal.py`, `plot_figure11.py`, `validate_fields.py` | Validation, reduction and plotting |
| `analyze_phase_spread.py`, `phase_spread.json` | Per-rank measured phase distribution for the efficiency audit |
| `pilot_field_validation.json` | Four-step pilot field and conservation screen |
| `matched_ideal_initial_state_validation.json` | One-rank initial fluid and magnetic field comparison |
| `build_configs/` | Executable configuration output and SHA-256 for all three physics builds |
| `raw_*.tar.gz` | Source/build/pilot and individual run logs, timing JSON, RSS, module and placement records |
| `legacy_wor201_reference/` | Archived old table-EOS PGen and job; PGen overlaid onto isolated final-source build copies for WOR-201 |

The full run directories and original HDF5 fields are retained at
`/work/mizutaniks/fld_final_perf_20261206/` on XD2000. Raw archives omit
large HDF5 fields but preserve performance and solver records. All four
weak-scaling node counts are complete and plotted. The final-source
ideal-gas implicit cost regression is confirmed; these data accurately
measure the pinned commit, and the paper handoff identifies the issue.
