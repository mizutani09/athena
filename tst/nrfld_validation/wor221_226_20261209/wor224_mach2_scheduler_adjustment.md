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
