#!/usr/bin/env bash
# Continue the fixed-source three-level N8192-equivalent Mach-5 pilot to t=0.04 s.
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --job-name=wor218_n8192_full
#SBATCH --output=/work/mizutaniks/wor218_n8192_20261209/jobs/n8192_full_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor218_n8192_20261209
binary=$root/output/fixed_n8192_pilot100/build/build_source/bin/athena
seed=$root/output/fixed_n8192_threelevel_4node400/radshock_mach5_amr.final.rst
input=$root/full_inputs/n8192_threelevel.input
run=$root/output/full_n8192_from_c400_job${SLURM_JOB_ID}
test "$SLURM_NTASKS" -eq 256
test "$(sha256sum "$binary" | cut -d' ' -f1)" = 23b050eb8f895717751d95086998b8c7dfcfb622ac2dd4196b41059f9e111ad3
test -f "$seed" && test -f "$input"
mkdir "$run"
mkdir "$run/output"
cp "$seed" "$run/seed.rst"
cp "$input" "$run/input.used"
cp "$0" "$run/job_script.sbatch"
sha256sum "$binary" "$run/seed.rst" "$run/input.used" > "$run/input_binary_seed.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$run/hosts.txt"
cd "$run"
/usr/bin/time -v -o resources.txt mpirun -np 256 "$binary" \
  -r seed.rst -i input.used -d output > stdout.log 2> stderr.log
grep -q 'Terminating on time limit' stdout.log
! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
test -s output/radshock_mach5_amr.final.rst
date -Ins > complete.txt
