# WOR-183/185/187 performance review (2026-12-04)

Open [index.html](index.html) in a browser. It is a static, offline-readable
index for the completed XD2000 performance figures and measurements. It
contains the matched HD/MHD/FLD sample weak-scaling plot, 3-D collapse and
convection strong-scaling plot, sample configuration A/B plot, measured
tables, solver timing, memory context, and provenance links.

The `MHD+FLD の倍率` section gives the direct, one-rank MHD versus MHD+FLD
ratio from job 350599. The 20-node NR-FLD/MHD ratio in the separate main
scaling figure compares nonmagnetic HD+FLD against MHD and is **not** the
incremental cost of adding FLD to MHD.
The common-EOS-table 1-rank cost matrix is also shown. Its FLD case is
nonmagnetic HD+FLD, so there is no matched table-EOS MHD+FLD versus MHD
cost ratio in the archived measurements.

`figures/` was copied byte-for-byte from the local
`athena/tst/nrfld_validation/wor183_paper_scaling_draft_20261129/` package.
`notes/` contains copies of selected WOR-183/187 Markdown records from the
same local worktree. Their exact SHA-256 values are listed in
`source_files.sha256`. `build_report.py` generates the HTML from the copied
JSON summaries. Run `python3 build_report.py` after updating the data.

This is a **viewing package**. It does not remeasure the unified WOR-114
application source, replace the raw XD logs, assert that the table-free
sample is representative of table-based collapse/convection, or include the
Lis experimental branch. The original WOR-187 source and binary hashes are
in `notes/wor187_source_handoff_20261130.md`.
