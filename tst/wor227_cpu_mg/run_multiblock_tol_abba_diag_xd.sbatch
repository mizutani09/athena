#!/bin/bash
# WOR-227: instrumented MG diagnostic, 256^3 coupled HD+FLD, 4 blocks/rank.
# Submit with sbatch --export=ALL,WOR227_BASE_ROOT=...,WOR227_BINARY=... this_file
# A: FGMRES 1e-8; B: 1e-6. Both keep strict Newton 1e-8.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=128
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:20:00
#SBATCH --job-name=wor227_mgdiag_abba2
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
binary=${WOR227_BINARY:?}
root=/work/mizutaniks/wor227/tol_abba_diag_multiblock_20261210
job=$root/job_${SLURM_JOB_ID}
mkdir -p "$job"
test -x "$binary"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
date -Is > "$job/start_time.txt"
hostname > "$job/submit_host.txt"
scontrol show job -d "$SLURM_JOB_ID" > "$job/slurm_job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$job/nodes.txt"
sha256sum "$binary" > "$job/binary.sha256"
sha256sum "$0" > "$job/runner.sha256"
printf 'source_commit=41f2876a872bdc729d2e3ce79a73b4e32b9eef1a\nsrc_tree=973ea5d83035da38bcbe24e717d88b3db0ae30a2\ninstrumented_mg=1\njob_id=%s\nnodes=2\nranks=128\nranks_per_node=64\nblocks_per_rank=4\n' "$SLURM_JOB_ID" > "$job/manifest.txt"

input=$base_root/source/inputs/radiation/athinput.nrfld_lis_performance_ideal_64
sha256sum "$input" > "$job/input.sha256"
awk '/^<output2>/{exit} {print}' "$input" > "$job/input.template"
sha256sum "$job/input.template" > "$job/effective_input.sha256"

for arm in A1 B1 B2 A2; do
  run_dir=$job/$arm
  mkdir -p "$run_dir"
  cp "$job/input.template" "$run_dir/input.template"
  if [[ $arm == A* ]]; then tol=1.0e-8; else tol=1.0e-6; fi
  args=(mesh/nx1=256 mesh/nx2=256 mesh/nx3=256
    meshblock/nx1=32 meshblock/nx2=32 meshblock/nx3=32
    problem/dt=1.0e-5 time/nlim=20 time/tlim=1e60
    "nrfld/fgmres_threshold=$tol"
    nrfld/fgmres_restart=10 nrfld/fgmres_max_iterations=300)
  printf '%q ' "${args[@]}" > "$run_dir/runtime.args"
  date -Is > "$run_dir/start_time.txt"
  squeue -h -w "$SLURM_JOB_NODELIST" -o '%i %P %T %C %N' > "$run_dir/coscheduled_before.txt"
  cd "$run_dir"
  srun --mpi=pmi2 --cpu-bind=cores -N2 -n128 --ntasks-per-node=64 \
    "$binary" -i input.template "${args[@]}" > stdout.log 2> stderr.log
  date -Is > "$run_dir/end_time.txt"
  squeue -h -w "$SLURM_JOB_NODELIST" -o '%i %P %T %C %N' > "$run_dir/coscheduled_after.txt"
  grep -q 'Terminating on cycle limit' stdout.log
  test "$(grep -c '^\[NR\] status=converged' stdout.log)" -ge 20
  test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq 128
  sha256sum ./*.hst ./performance_rank*.json > "$run_dir/output.sha256"
done
date -Is > "$job/end_time.txt"
printf 'PASS\n' > "$job/complete"
