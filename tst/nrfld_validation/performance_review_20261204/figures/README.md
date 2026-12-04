# NR-FLD parallel-scaling figures: provisional paper package

Created 29 November 2026 from completed XD2000 runs. This is a **draft** for
the FLD implementation paper. The original HD/MHD/FLD comparison figure
uses the first completed scaling campaign. The later, same-build FLD
1/5/10/20-node tuning campaign is plotted separately in
`sample_combined_weak_20261129.svg`.

## Recommended figure

Use `matched_physics_weak_20261129.svg` as the current main scalability
figure draft. It uses the final matched-layout HD/MHD series and the
selected FLD series, each with three repeats on M-test-a. Its caption
is in `caption_matched_physics_20261129.md`. The older
`weak_scaling_64cube_draft.svg` records the earlier two-repeat campaign
and should not be used for the final three-physics comparison.
Both figures show
Panel (a) follows the quantity in [Stone et al. (2020), Athena++,
Fig. 33, §III.6.3](https://arxiv.org/html/2005.06651): zone-cycles per
second **per MPI rank**, with one 64³-cell MeshBlock/rank. Panel (b) adds
efficiency relative to the same variant on one full XD2000 node:
`E_weak(N) = T(1 node)/T(N nodes)`. The paper uses an 8-node reference
for its reported 97% HD and 95% MHD efficiencies over 8–250 nodes on a
Cray XC50; our machine, reference, physics problem, and range differ.
Those published percentages are context, **not** points on our curves.

`strong_scaling_3d_draft.svg` is a separate supplementary/application
figure. Collapse and convection hold their 3-D restarts fixed, with
`E_strong(R) = T(R0)/T(R) × R0/R`. The 64-rank collapse anchor uses only
part of one 112-core node. The face-fast collapse candidate is about
19% faster at 560 ranks despite its slightly lower *normalized* strong
efficiency; compare absolute times in `scaling_summary.json`.

## Included files

| File | Purpose |
| --- | --- |
| `weak_scaling_runs.csv` | Raw two-repeat sample run time per measured step, with job IDs and partitions. Includes the original FLD 1/5-node control even though that short series is not in the figure. |
| `strong_scaling_runs.csv` | Raw two-repeat 3-D collapse and convection timings. |
| `plot_scaling.py` | Recreates both figures and `scaling_summary.json` from the two CSVs. |
| `weak_scaling_64cube_draft.svg` | Editable vector main figure. |
| `strong_scaling_3d_draft.svg` | Editable vector supplementary figure. |
| `scaling_summary.json` | Derived medians, rates, and efficiencies. |
| `caption_draft.md` | English paper caption drafts and publication checks. |
| `sample_combined_weak_runs.csv` | Raw three-repeat, same-build 1/5/10/20-node FLD layout × inner-tolerance A/B; 42 records with job IDs, iteration counts, and true residuals. |
| `plot_sample_combined.py` | Recreates the FLD tuning figure and its JSON summary. |
| `sample_combined_weak_20261129.svg` | Editable vector FLD tuning figure; PDF and PNG are also generated locally. |
| `sample_combined_summary.json` | Derived medians, per-rank throughput, and same-variant weak efficiencies. |
| `caption_sample_combined_20261129.md` | Standalone English caption for the FLD tuning figure. |
| `hdmhd_matched_weak_runs.csv` | Three-repeat HD/MHD run records at 1/5/10/20 nodes with the selected elongated grids. |
| `plot_matched_physics.py` | Recreates the matched three-physics figure and summary from the HD/MHD and FLD CSVs. |
| `matched_physics_weak_20261129.svg` | Preferred editable vector draft; matching PDF and PNG are generated locally. |
| `matched_physics_summary.json` | Matched layout medians, efficiencies, and timing ratios. |
| `caption_matched_physics_20261129.md` | Preferred English caption and remaining validation limits. |

The plot script also writes PDF and 300-dpi PNG to the local output
directory. Run `python3 plot_scaling.py --outdir /desired/path` with
Matplotlib. The SVGs, CSVs, Python, JSON, and Markdown are UTF-8 text and
can be kept together in Dropbox.

## Methods and limits

* The sample is a smooth periodic, table-free 3-D problem. Every rank owns
  one 64³-cell MeshBlock, so global cells grow from 29.36 million at one
  node to 587.20 million at 20 nodes. It is a **weak-scaling** test, unlike
  the fixed-restart 3-D application figure.
* Each run has 30 cycles; cycle 1 warms up timing, and 29 steps are
  measured. `seconds_per_step` is the **maximum rank's** cumulative
  measured wall time divided by 29. Each plotted center is the median
  of two runs in the older figure and three in the matched figure. Whiskers/ranges span observed runs or their propagated
  efficiency bounds; they are **not** statistical confidence intervals.
* The FLD 1–20-node series uses the opt-in hydro/diffusion closure build,
  FMG predictor with FGMRES fallback, and fixed 2+2 MG smoothing. It is
  **not yet a claim about the current local production binary**. HD and
  MHD use the same table-free sample and per-rank cell count. In the
  older two-repeat campaign, MHD was measured only at 10 and 20 nodes;
  its efficiency therefore does not appear in that older figure's
  panel (b). The preferred matched figure has MHD at all four node
  counts and reports its one-node-normalized efficiency.
* The older two-repeat campaign used `M-large-a` at 10 nodes and
  `M-test-a` at 1, 5, and 20 nodes; its MHD 10-node pair varies
  materially. The preferred matched campaign uses `M-test-a` and
  three repeats at every 1/5/10/20-node point for HD/MHD/FLD.
* The original FLD figure's 20-node median is 1.256754 s/step versus
  0.953800 at one node, giving **75.89%** weak efficiency. HD gives
  **95.48%** over the same nodes. The later FLD tuning screen uses a
  separately repeated campaign on M-test-a: the fastest 20-node
  elongated/`1e-5` variant is 0.967093 s/step and 80.78% efficient
  versus its own 0.781200 s/step one-node anchor. All three tuning
  jobs completed with unchanged 2+2 smoothing, 59 Newton iterations
  in the timed steps, and maximum true nonlinear residual below
  `4.82e-11`. Their FGMRES iteration counts differ with layout and
  node count, so the gain is not purely an MPI effect. The combined
  20-node variant has a conserved-history gate (relative mass drift
  2.91e-12; total gas-plus-radiation energy drift 3.13e-10). Final
  spatial fields were later saved and compared on the same 20-node
  elongated grid and binary (WOR-187 jobs 351342/351344): the largest
  final field-scale relative difference is 1.14e-12, with a true
  nonlinear residual below 4.82e-11. The matched HD/MHD series completed
  on the same queue and grids, giving 94.14%/96.51% weak efficiency;
  FLD gives 80.78%. At 20 nodes FLD costs 13.38× HD and 5.37× MHD
  per step. The 3-D collapse/convection short field pilots passed, but
  three-repeat five-node timing showed no speed gain from the relaxed
  inner tolerance. The sample restart check also passed at 1 and 20
  nodes, with at most 2.306e-14 field-scale relative difference. Keep
  the figure provisional until the reconstructed source and associated
  build are reviewed as a publication commit;
  the sample speedup is not a general 3-D application speedup.

`../wor187_source_handoff_20261130.md` identifies the frozen XD source,
binary and input hashes, and records why the tested build is not yet a
Git-tagged publication source.
Clean XD rebuilds of HD, MHD, and FLD passed short full-field A/B checks.
In a separate
three-repeat 1/20-node timing batch, the original and rebuilt binaries
had overlapping step-time ranges; their batch-specific weak efficiencies
were 83.68% and 77.87%. The plotted 80.78% remains the frozen matched
HD/MHD/FLD campaign result, and all three measurements remain below the
90% target. The replay batch is a provenance check, not a replacement
for the matched three-physics series.

Raw XD locations:
`/work/mizutaniks/wor183/paper64_runs/five_x_long_multinode_350898/`,
`/work/mizutaniks/wor183/paper64_runs/five_x_large_350913/`, and
`/work/mizutaniks/wor183/paper64_runs/five_x_large_350914/`.
The 3-D raw A/B data are in
`/work/mizutaniks/wor183/runs/application_mgfast_screen_{351166,351176,351171,351173,351174}/aggregate.json`.
The WOR-187 full-volume sample comparison is in
`/work/mizutaniks/wor183/paper64_runs/wor187_field20_351342/field_comparison.json`;
the five-node application timings are in
`/work/mizutaniks/wor183/runs/wor187_collapse_timing_351352/` and
`/work/mizutaniks/wor183/runs/wor187_convection_timing_351353/`.
The 20-node sample restart comparison is in
`/work/mizutaniks/wor183/paper64_runs/wor187_restart20_351521/restart_comparison.json`.

