# WOR-224 Mach 2 full-run scheduler adjustment

Job 359838 was submitted with `wor224_xd_mach2_full.sbatch` on `M-large-a`, four-hour limit. On 2026-12-09 it was briefly moved while pending to `P-large-a` with `scontrol update JobId=359838 Partition=P-large-a` to test whether the validation run could start sooner. The P queue estimate moved to 2026-12-10 16:48 JST, so the job was returned to `M-large-a` with the analogous `scontrol update`. The user authorized P queues for numerical validation. There was no duplicate submission, run, or change to the executable/input.

The pilot was only 10 steps and its measured solver time supported a shorter wall allocation. The pending job's **Slurm time limit only** was reduced to two hours with `scontrol update JobId=359838 TimeLimit=02:00:00`; its 2026-12-09 17:24 JST start estimate was restored. The physical end time `t=0.05`, solver thresholds, input, source and binary are unchanged. The final `slurm_job.txt` inside the run and `sacct` take precedence over the original `#SBATCH --time=04:00:00` header for the actual allocation. In this XD environment `scontrol update` prints account-policy warnings about node count/memory even when the job fields change; the post-update `scontrol show job` and `squeue` entries were checked explicitly.

## 2026-12-10 outcome and recovery

Job 359838 started on 2026-12-09 21:20 JST but timed out after 2:00:19
while its first case (`N256/PLM`) was only at cycle 401, `t=0.00194212`
versus the required `t=0.05`. Its `slurm_job.txt` records **AllocTRES=cpu=1**
and `NumTasks=1`, despite a request for eight MPI ranks; this is an MPI
placement/resource-allocation failure, not a demonstrated solver convergence
failure. The partial output is retained at
`/work/mizutaniks/wor221_226_20261209/output/wor224_mach2_full_job359838/`
and cannot be used for the resolution comparison.

The corrected `wor224_mach2_full_cpu8.sbatch` requests eight tasks per node,
asserts `AllocTRES>=8` before launching, and runs one of the four original
physical-end inputs per job without changing the source or binary. P-large-a
jobs 360827–360830 were submitted for `N256/PLM`, `N256/PPM`, `N512/PLM`,
and `N512/PPM`, respectively. Each has a two-hour limit. Final physical-end
and steady-state conclusions remain pending.

The 10-step 8-CPU pilot took about 2.3 seconds for N256, including startup.
At the original physical end this implies roughly 10,000 steps for N256;
doubling the grid may roughly quadruple total N512 work. To avoid another
preventable timeout, the **still-pending** N512 jobs 360829/360830 were
canceled and replaced by 360838/360839 with four-hour Slurm limits. The
N256 jobs 360827/360828 retain two-hour limits. No run or physical input
was lost in this pending-job replacement.

The subsequent 200-step rate pilot job 360853 started in M-test-a with eight
allocated CPUs and completed in 28 seconds (exit 0). Measured launcher
wall times were 10.50 s for N256/PLM and 14.85 s for N512/PLM. The
corresponding physical times were 0.000969238 and 0.000486777 s, so a
simple fixed-rate extrapolation to `t=0.05` gives about **9.0 minutes**
for N256 and **25.4 minutes** for N512. These are estimates, not measured
full-run times; evolution of CFL timestep, solver iterations and queue
sharing may change them.

At the author's request to use shorter queues where credible, the still
pending N256 P-large jobs 360827/360828 were canceled and replaced by
P-debug jobs **360854/360855** with 15-minute limits and the same original
physical inputs. The still-pending N512 P-large jobs 360838/360839 were
canceled and replaced by P-test-a jobs **360856/360857** with 30-minute
limits. Because the N512 projection leaves only about five minutes of
margin, the N512 inputs change **only** `output4/dt` from `1e60` to
`0.01`, adding restart checkpoints at physical times 0.01, 0.02, 0.03,
and 0.04 s. The exact one-line input diff and SHA manifest are in
`wor224_mach2_short_inputs/`. The production source, physics, time
integrator, reconstruction and solver thresholds are unchanged. A timed
out N512 job must be restarted and audited before it is scientific data.

## Final short-queue outcome

All four corrected jobs completed without restart and passed the numerical
audit at physical `t=0.05`: 360854 N256/PLM (P-debug, 4:54), 360855
N256/PPM (P-debug, 6:04), 360856 N512/PLM (P-test-a, 18:39), and 360857
N512/PPM (P-test-a, 23:19). Slurm recorded `AllocTRES=cpu=8` for each;
all exit codes were zero. The results and their limits are in
`WOR224_PLM_PPM_comparison.md` and `wor224_mach2_cpu8_results/`.
