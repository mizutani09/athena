# SQUID fixed-source HD/MHD/MHD+FLD repeat campaign (2026-12-13)

User requested the three physics variants be measured as a **set** on every allocation and repeated for 1–64 nodes with about 200 node-hours total. The original four full sets across seven node counts consumed 36.0872 measured node-hours. The 2026-12-12 MHD-only diagnostic consumed 7.7561 measured node-hours. Based on the original 9.0218 node-hours per seven-size sweep, adding 16 full sweeps would cost about 144.35 node-hours, bringing these 1–64-node measurement campaigns to about 188.2 node-hours in total. This excludes older unrelated pilots, failed large-node diagnostics, scheduler wait and the center's final point accounting. The new number of sweeps is specified **before seeing their scaling medians**; it will not be increased simply to obtain a monotone curve. If measured consumption rises unexpectedly or a new configuration stalls, stop and reassess before submitting more sweeps.

The fixed publication source, binaries and input are unchanged. The exact `run_trio64_repeat_body.sh` differs from `run_64rank_series_body.sh` only in its output-directory name and timeout caps. It still runs HD→MHD→MHD+FLD sequentially in each independent PBS allocation, one 64³ MeshBlock per MPI rank, 64 ranks/node, near-cubic uniform layouts, fixed `dt=1e-4`, 1 warm-up + 90 timed steps and the same performance JSON settings. The new per-variant inner limits are HD 90 s, MHD 120 s and MHD+FLD 300 s, under an eight-minute PBS request. Previous complete variant durations were much shorter, but valid runs that exceed the cap will be retained as incomplete/timeout observations, not silently converted into performance points. Every completed valid slow measurement is retained. The 256/512-node held jobs stay untouched.

Source commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`; binaries SHA-256: HD `44d6528d984b993efe80e7c66b116e8e81d93082a87daff5aee9141700544a4b`, MHD `7866b0b3c4dc788438ec6903b937c12eea2d9b99f5c3a9bec9644c61e2445259`, MHD+FLD `fc1a91daf9c51b7870030a79f62fd6e2dbf50a0cb5df558a654aa7a404bd7121`; input `36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`.

Run generation: `make_trio64_repeats.py`; body: `run_trio64_repeat_body.sh`; PBS wrappers: `run_trio64_repeat_n*.pbs`. All rank logs stay under `/sqfs/work/K2513/u6c645/wor229_20261210/trio64_n<N>_0:<jobid>.sqd`. A four-sweep wave is submitted only after the prior wave's completion and cost are reviewed. Original figure data and paper files remain unchanged.

## Submitted jobs

| Sweep | 1 node | 2 nodes | 4 nodes | 8 nodes | 16 nodes | 32 nodes | 64 nodes |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 1 | `1886031.sqd` | `1886032.sqd` | `1886033.sqd` | `1886034.sqd` | `1886035.sqd` | `1886036.sqd` | `1886037.sqd` |
| 2 | `1886048.sqd` | `1886049.sqd` | `1886050.sqd` | `1886051.sqd` | `1886052.sqd` | `1886053.sqd` | `1886054.sqd` |
| 3 | `1886055.sqd` | `1886056.sqd` | `1886057.sqd` | `1886058.sqd` | `1886059.sqd` | `1886060.sqd` | `1886061.sqd` |
| 4 | `1886062.sqd` | `1886063.sqd` | `1886064.sqd` | `1886065.sqd` | `1886066.sqd` | `1886067.sqd` | `1886068.sqd` |
| 5 | `1886198.sqd` | `1886199.sqd` | `1886200.sqd` | `1886201.sqd` | `1886202.sqd` | `1886203.sqd` | `1886204.sqd` |
| 6 | `1886205.sqd` | `1886206.sqd` | `1886207.sqd` | `1886208.sqd` | `1886209.sqd` | `1886210.sqd` | `1886211.sqd` |
| 7 | `1886212.sqd` | `1886213.sqd` | `1886214.sqd` | `1886215.sqd` | `1886216.sqd` | `1886217.sqd` | `1886218.sqd` |
| 8 | `1886219.sqd` | `1886220.sqd` | `1886221.sqd` | `1886222.sqd` | `1886223.sqd` | `1886224.sqd` | `1886225.sqd` |
| 9 | `1886245.sqd` | `1886246.sqd` | `1886247.sqd` | `1886248.sqd` | `1886249.sqd` | `1886250.sqd` | `1886251.sqd` |
| 10 | `1886252.sqd` | `1886253.sqd` | `1886254.sqd` | `1886255.sqd` | `1886256.sqd` | `1886257.sqd` | `1886258.sqd` |
| 11 | `1886259.sqd` | `1886260.sqd` | `1886261.sqd` | `1886262.sqd` | `1886263.sqd` | `1886264.sqd` | `1886265.sqd` |
| 12 | `1886266.sqd` | `1886267.sqd` | `1886268.sqd` | `1886269.sqd` | `1886270.sqd` | `1886271.sqd` | `1886272.sqd` |
| 13 | `1886295.sqd` | `1886296.sqd` | `1886297.sqd` | `1886298.sqd` | `1886299.sqd` | `1886300.sqd` | `1886301.sqd` |
| 14 | `1886302.sqd` | `1886303.sqd` | `1886304.sqd` | `1886305.sqd` | `1886306.sqd` | `1886307.sqd` | `1886308.sqd` |
| 15 | `1886309.sqd` | `1886310.sqd` | `1886311.sqd` | `1886312.sqd` | `1886313.sqd` | `1886314.sqd` | `1886315.sqd` |
| 16 | `1886316.sqd` | `1886317.sqd` | `1886318.sqd` | `1886319.sqd` | `1886320.sqd` | `1886321.sqd` | `1886322.sqd` |

Completion-count repairs: sweep 17 has only 16 nodes (`1886327.sqd`) and 64 nodes (`1886328.sqd`). These are complete HD→MHD→MHD+FLD allocations with the same script and limits; the two original timeout receipts remain in the dataset as failures.

Sweep 1 passed all seven complete HD/MHD/MHD+FLD sets and consumed 7.7458 measured node-hours. The compact receipts are in `results/raw/trio64_n*_<jobid>_receipt.tar.gz`; all-rank files remain in the SQUID stage. Sweeps 2–4 were submitted after this gate. The summary and median/Q1–Q3 plot scripts read only complete seven-size sweeps and leave the original four-run figure data unchanged.

Sweeps 1–4 passed all 28 jobs and consumed 31.0660 measured node-hours. Sweeps 5–8 were submitted after this gate. At the observed rate, all 16 new sweeps would consume about 124.3 node-hours; the original four full sweeps and the prior MHD-only diagnostic bring the recorded 1–64-node campaigns to about 168.1 node-hours. This remains a projection until all jobs finish.

Sweep 6, 16 nodes (`1886209.sqd`) timed out in FLD (`status=124` after the 300-second inner cap). HD and MHD finished, but the allocation is **not** a complete three-model measurement. FLD stdout reached only cycle 8 and showed Newton convergence through that point; stderr was empty. The compact receipt preserves this as a censored failure. Its allocation consumed 1.5782 node-hours. The summary includes all other complete three-model jobs individually, including those from the same seven-size sweep, and writes failures separately to `results/aggregate/trio64_failures.csv`. The plotting script displays the sample count range when counts differ. No later sweep was submitted before this failure was checked.

Sweeps 1–8 ended with 55 complete jobs and one time-limited job. They consumed 61.1897 and 1.5782 node-hours respectively (62.7679 total). Sweeps 9–12 were submitted after this gate. The measured FLD median at 16 nodes is about 1.7 seconds per step; the failed FLD completed only eight cycles in 300 seconds, so its stall is an outlier in execution progress, not a valid complete-step timing.

Sweeps 1–12 ended with 83 complete jobs and one time-limited job. They consumed 92.3333 and 1.5782 node-hours respectively (93.9115 total). Sweeps 13–16 were submitted after this gate.

Sweeps 1–16 ended with 110 complete jobs and two time-limited FLD jobs. The second timeout was sweep 15, 64 nodes (`1886315.sqd`), which reached cycle 31 before the same 300-second inner cap. The completed jobs consumed 119.1977 node-hours; the two time-limited jobs consumed 8.0467 node-hours, so all new jobs through sweep 16 consumed 127.2444 node-hours. With the original 36.0872 and prior MHD-only 7.7561, the related 1–64-node campaign total is 171.0877 measured node-hours. Two completion-count repairs were submitted to bring both affected node counts to 20 complete sets, without discarding the timeout records.

## Final outcome

Both repair jobs passed, yielding 20 complete three-model allocations per node count (140 total, 420 valid model runs). The 114 new submitted jobs comprised 112 complete sets and two time-limited FLD sets. Measured new usage was 124.1582 node-hours for complete jobs plus 8.0467 for the failures, or **132.2049 node-hours**; the related 1–64-node campaign subtotal including the original trio and the earlier MHD-only diagnostic was **176.0482 node-hours**, below the requested approximate 200-node-hour target. The center's billed points may differ.

All 114 compact receipts are checksummed in `results/raw/trio64_repeat_SHA256SUMS`. The final 20-set median and inclusive Q1–Q3 values are in `results/aggregate/trio64_combined_median_iqr.csv`; run-level records and censored failures are in the neighboring CSVs. A paper-agent handoff with throughput, efficiency and interpretation is in `paper_handoff_trio64_20261213.md`. The paper figure and source are unchanged. Median complete-step time is monotone increasing for HD and MHD+FLD. MHD has a 0.077% 2→4-node decrease with overlapping Q1–Q3 intervals, which remains in the figure and is not interpreted as a physical speedup.
