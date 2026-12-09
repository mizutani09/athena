#!/bin/bash
# Longer A/B runs with the exact binaries built by jobs 360003/360004 and
# 360018/360019. No build, source, or original output is modified.
# Required: WOR227_BASE_ROOT, WOR227_TRIAL_ROOT, WOR227_CASE=gravity|fld,
# WOR227_BASE_JOB, WOR227_TRIAL_JOB.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=wor227_mg_longab
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
trial_root=${WOR227_TRIAL_ROOT:?}
case_name=${WOR227_CASE:?}
base_job=${WOR227_BASE_JOB:?}
trial_job=${WOR227_TRIAL_JOB:?}
job=$trial_root/runs/${case_name}_long_${SLURM_JOB_ID}
mkdir -p "$job/runs"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
env | grep -E '^(ATHENA_|I_MPI_|OMP_)' | sort > "$job/environment.txt"
printf 'base_job=%s\ntrial_job=%s\ncase=%s\njob_id=%s\n' \
  "$base_job" "$trial_job" "$case_name" "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$base_root/source/tst/wor227_cpu_mg/run_extended_ab_xd.sbatch" > "$job/runner.sha256"

base_dir=$base_root/runs/${case_name}_${base_job}
trial_dir=$trial_root/runs/${case_name}_${trial_job}
base_bin=$base_dir/build/bin/athena
trial_bin=$trial_dir/build/bin/athena
input=$base_dir/run/input.template
test -x "$base_bin" && test -x "$trial_bin" && test -f "$input"
sha256sum "$base_bin" "$trial_bin" "$input" > "$job/inputs.sha256"
if [[ $case_name == gravity ]]; then
  args=(mesh/nx1=64 mesh/nx2=32 mesh/nx3=32
    meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8
    time/nlim=50 time/tlim=1e60
    output1/dt=-1 output1/dcycle=1 output2/dt=-1 output2/dcycle=0)
elif [[ $case_name == fld ]]; then
  args=(time/nlim=200 time/tlim=1e60
    output1/dt=-1 output1/dcycle=1)
else
  echo "Unknown WOR227_CASE: $case_name" >&2
  exit 2
fi
printf '%q ' "${args[@]}" > "$job/runtime.args"

for label in A1 B1 B2 A2; do
  run_dir=$job/runs/$label
  mkdir -p "$run_dir"
  cp "$input" "$run_dir/input.template"
  if [[ $label == A* ]]; then binary=$base_bin; else binary=$trial_bin; fi
  cd "$run_dir"
  printf '%s before %s\n' "$(date -u +%FT%TZ)" "$label" >> "$job/node_jobs.txt"
  squeue -h -w "$SLURMD_NODENAME" -o '%i %u %T %C' >> "$job/node_jobs.txt"
  srun --mpi=pmi2 --cpu-bind=cores -N1 -n8 --ntasks-per-node=8 \
    "$binary" -i input.template "${args[@]}" > stdout.log 2> stderr.log
  printf '%s after %s\n' "$(date -u +%FT%TZ)" "$label" >> "$job/node_jobs.txt"
  squeue -h -w "$SLURMD_NODENAME" -o '%i %u %T %C' >> "$job/node_jobs.txt"
  grep -q 'Terminating on cycle limit' stdout.log
  test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq 8
  sha256sum ./*.hst ./performance_rank*.json > output.sha256
done

cmp -s "$job/runs/A1/"*.hst "$job/runs/B1/"*.hst \
  && printf 'identical\n' > "$job/hst_compare.txt" \
  || printf 'different; inspect numerical tolerance\n' > "$job/hst_compare.txt"
printf 'PASS\n' > "$job/complete"
