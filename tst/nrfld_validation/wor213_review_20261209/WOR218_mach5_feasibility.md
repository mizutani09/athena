# WOR-218: Mach-5 N8192-equivalent refinement feasibility

This is an optional precision extension. No N8192 physical accuracy
claim is made from a pilot. The existing WOR-100 N4096 one-level AMR
result used an older source tree `65239ffcc43a631862051e0ce9155689ea838132`;
its t=0.04 s profile remains a historical comparison, not a
source-matched spatial-convergence pair with the present fixed code.
WOR-208 found the existing spike to occupy only about two finest cells
and documented cell averaging and subcell phase effects; the current
paper's bulk shock claim does not require N8192.

The new source is exactly the immutable execution commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`,
`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`, transferred
to XD as a Git archive with SHA-256
`f15df0813865f94907324160c92d28d7575e4bb6d64354b4fbe08400ed4cdb15`.
The radiative-shock PGen SHA-256
`cd2d9fd0c110b6264a17e5785d9b832a04602de27819aebaebabec7e80b90f9c`
matches the old WOR-100 PGen byte for byte. Build: double precision,
g++/mpicxx `-O3`, MPI, HDF5 single-precision output, native Newton /
FGMRES+MG. The binary SHA-256 is
`23b050eb8f895717751d95086998b8c7dfcfb622ac2dd4196b41059f9e111ad3`.
Pilot inputs, Slurm records and full logs are also in the compact
`wor218_pilot_receipts_20261209.tar.gz` bundle, SHA-256
`c79584a951958cc3f18bac7c3f301917994c8a1696b89d969ea622eec874235e`,
under the WOR-213 Dropbox `raw_packages` directory. The full pilot HDF
and restarts remain on XD.

## One-level AMR pilot, root N4096

The base mesh doubles WOR-100's x resolution from 2048 to 4096 over
the unchanged x-domain [-4000,2000] cm. The transverse 4×4 domain
width halves to keep cubic root cells; one adaptive level gives
`dx_min=0.732421875` cm, N8192-equivalent. The input diff from the
old N4096-AMR case contains only this geometry plus pilot cycle/output
controls. Mach 5 physics, boundary conditions, material parameters,
CFL=0.3, `tlim=0.04 s`, fixed limiter, and input solver settings
`nr_threshold=1e-8` and `threshold=1e-10` are unchanged. The
actual FGMRES target printed in the pilot is `1e-8`.
The effective pilot input SHA-256 is
`8b8ac99fcb1ecde174d15d50bf91395a982fce86a16a87c752ec79b3baf80c43`.

XD M-test-a job 359420 used two exclusive nodes and 128 ranks. The
100-cycle pilot reached t=2.64601494564e-5 s in 94.76 s wall with
diagnostic HDF every step; this wall rate includes heavy I/O. It had
1026 final MeshBlocks and levels 0/1, all 104 recorded Newton solves
strictly converged, 200 FGMRES calls, no relaxed acceptance, and positive
gas/radiation fields. This is sizing only. The largest recorded
Slurm job-step MaxRSS was 12,506,236 KiB; it is an aggregate step
record, not peak RSS per MPI rank. Exact pilot input, manifest, summary,
Slurm record, module list and logs are in
`/home/kosuke/simulation/wor213_runs_20261209/wor218_pilot_359420`;
full HDF remains on XD at
`/work/mizutaniks/wor218_n8192_20261209/output/fixed_n8192_pilot100`.

The base-N4096 multigrid setup logs a coarse level of 1024×1×1 and
warns that this coarsest solve is inefficient. Job 359422 repeated a
400-cycle interval with suppressed HDF output. It reached
`t=1.00355016649e-4 s` in 251.70 s solver-launch wall,
or 0.6293 s/global cycle, with strict convergence and no fatal text.
Its job-step MaxRSS was 11,957,912 KiB. Taking the observed early
`dt≈2.5e-7 s` as a rough bound gives about 160,000 cycles and 28 h
on two nodes to reach `t=0.04 s`; this is a **sizing estimate**, not
an observed full-run runtime. Late dt and AMR load may change.
XD job 359423 tested a two-level AMR alternative based on root N2048
with unchanged root geometry and `numlevel=3`. It ran 100 cycles
to `t=2.64601617942e-5 s` in 36.92 s on two nodes/128 ranks,
with 104/104 physical Newton solves strictly converged; five
`dt_zero_initialization` statuses are excluded from that denominator.
There was no fatal text. The initial HDF
contains levels 0/1/2 and measured `dx_min=0.7324219` cm.
The final restart has 589 blocks: 509 at root, 16 at level 1,
and 64 at level 2. Thus the finest level persists through the pilot.
`wor218_restart_levels.py` reads that restart's MeshBlock ID list
without loading its cell data. Job 359425 measured a sparse 400-cycle
interval on four nodes/256 ranks in 105.95 s, or 0.2649 s/step.
The early-dt extrapolation is then about 11.8 h to `t=0.04 s`;
MPI scaling from two to four nodes is weak for this small cross-section.
Job 359427 tested a root-N1024, three-level AMR option with the same
finest cell width. It completed 100 cycles in 30.28 s on two nodes;
the final restart has 585 blocks, including 256 on level 3, and the
last dt is 2.48469477e-7 s. All 104 physical Newton solves converged;
the seven other status lines are dt-zero initialization. Its smaller
root grid reduces the MG coarse level, but more cells occupy the
finest level. Job 359428 measures a sparse 400-cycle interval on four
nodes/256 ranks to assess its full-run feasibility.

Job 359428 has now completed normally (Slurm exit 0:0). The same
three-level geometry advanced 400 cycles to `t=1.0035534704e-4 s`
with launcher wall 71.55 s, or 0.178875 s/cycle, on four nodes/256
ranks. All 400 positive-dt Newton solves strictly converged; the 19
dt-zero initialization statuses are excluded. The worst final nonlinear
L2/max defects were `4.76e-12/4.30e-10`. All 800 FGMRES calls achieved a
true relative linear residual at most `9.94e-9` against the `1e-8` target;
there were no inexact, precision-floor or roundoff acceptances and no fatal
log lines. The final restart retains 585 MeshBlocks at levels
0/1/2/3 = 253/12/64/256 and the same finest spacing. The Slurm job-step
MaxRSS is 12,443,128 KiB, an aggregate step record rather than peak RSS
per rank. The measured interval covers only 0.25% of the requested
physical time; it does not test stationarity or spike accuracy. A rough
constant-early-`dt` and constant-wall-rate projection is about eight hours
on four nodes for N8192 alone. Late AMR load and timestep can change this,
and a source-matched N4096 control requires additional time. These are
feasibility estimates, not completed-run costs.

The raw 359428 input, build/binary SHA, full stdout, Slurm record and
resource usage are in `wor218_pilot_359428_receipts_20261209.tar.gz` under
the WOR-213 Dropbox `raw_packages` directory (SHA-256
`8fa4bf31c0aae2e6178b2e234be8244c9c03494df6948e74bfe36925d947db08`).
`wor218_pilot_log_reduce.py` regenerates
`wor218_pilot_359428_summary.json` from those logs. The full restart
remains on XD at
`/work/mizutaniks/wor218_n8192_20261209/output/fixed_n8192_threelevel_4node400/`.

No result from either pilot enters a Mach-5 convergence plot. A formal
N4096→N8192 trend with fixed source would additionally require a
fixed-source N4096 reference at the same physical endpoint and a
steady-state/phase/cell-average analysis. Previous older-source
N4096 data alone cannot establish that trend.

## Full-run submission after author request (2026-12-09)

The author requested the continuation after reviewing the pilot. An
initial 20-cycle restart smoke job `359724` numerically reached cycle
420, wrote a final restart and terminated on the requested cycle limit.
All 27 recorded NR statuses were `converged`; 40 FGMRES solves had a
maximum true relative residual `7.03e-9` below the `1e-8` target, with
no fatal text. Its shell postcheck looked for a trailing space after
`cycle=420` and returned exit 1. This was a **script check failure**,
not a solver failure. Its dependent full job `359725` was cancelled
before starting. A corrected smoke job `359727` ran unexpectedly
slowly on shared node cna124; it was cancelled after the independently
validated job `359724` established restart correctness. Its dependent
job `359729` was also cancelled before starting. The cause of the
single-node slowdown was not determined, and no performance inference
is made from that job. Full N8192-equivalent job **`359738`** was
submitted directly to M-large-a, excluding cna124, with four exclusive
nodes and 256 ranks, a 23-hour limit, and unchanged `tlim=0.04 s`.
A new, source-matched N4096 AMR control job `359726` was submitted
independently to M-large-a with two exclusive nodes and 128 ranks, a
12-hour limit, and the same endpoint. Jobs `359738/359726` were
pending at this report update. Their final-state results and
any steady-state/convergence claims remain **unmeasured** at this point.

The runs use the same fixed binary SHA-256
`23b050eb8f895717751d95086998b8c7dfcfb622ac2dd4196b41059f9e111ad3`.
`wor218_prepare_full_inputs.py` generates both immutable inputs from
the archived WOR-100 template (SHA-256 `a980390e4d1c7541dfa53b8b91567daa765ea930cb7374dd8c14bfde94eb1b78`)
and checks that source hash. The resulting input SHA-256 values are
`f086c51d75ef8826c3eaef872e5ff04926a3980ee8d180989c5187ca2cb693c0`
for N4096 and
`34c670b7f38805e6e4f1740a111979db0da013fab9dfb3b4bebaaba3320b1362`
for N8192. The N4096 input changes only history/progress output
frequency and periodic restart interval from the archived template.
The N8192 input additionally uses root N1024, three AMR levels and a
transverse periodic box sized for cubic root cells, giving finest
`dx=0.732421875 cm`. Physics, boundaries, CFL, fixed limiter, native
Newton/FGMRES+MG settings and tolerances remain matched. Both save
slice HDF at `dt=0.002 s`, history every 100 cycles, and restart at
`dt=0.002 s`, plus final outputs. The N8192 full job restarts exactly
from cycle 400; the control begins from the initial condition. The
short restart smoke is a correctness check on one shared node; it is
not a performance measurement.

Submitted scripts and effective inputs are in this directory:
`wor218_n8192_restart_smoke.sbatch`, `wor218_n8192_full.sbatch`,
`wor218_n4096_control_full.sbatch`, and `wor218_full_inputs/`.
The copied XD scripts and inputs are in
`/work/mizutaniks/wor218_n8192_20261209/full_inputs/` and job
records/results will be in the same root's `jobs/` and `output/`.
Each job checks the binary SHA and writes its effective input,
job script, Slurm record, module list, SHA manifest, stdout/stderr,
resource report and periodic/final restart files into a new job-ID
directory. Numerical acceptance and comparison require later audit
of all solver statuses, final time, positivity, refinement coverage,
stationarity, aligned cell-averaged reference and phase sensitivity.

## Completed full-run assessment (2026-12-10)

The historical pending state above is superseded: both jobs 359726 and
359738 completed with exit 0:0 and reached `t=0.04 s`. Their full
numerical, solver-log, phase and stationarity audit is in
`wor218_full_results/WOR218_full_run_assessment.md`. The full-run
comparison is valid as an interim diagnostic, but its late-time spike
variability prevents a paper claim of N4096→N8192 spatial convergence.
