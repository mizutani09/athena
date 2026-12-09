#!/bin/bash
# Fixed-source NR-FLD 3-D scaling: 32^3 cells x 8^3 blocks on M-test-a.
# Submit with --nodes=2|4 --ntasks=128|256 --ntasks-per-node=64.
# Required: WOR227_BASE_ROOT, WOR227_MULTI_ROOT, WOR227_BINARY,
# WOR227_SOURCE_COMMIT, WOR227_SRC_TREE, WOR227_RUNNER_COMMIT.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=128
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:20:00
#SBATCH --job-name=wor227_fld_multinode
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
root=${WOR227_MULTI_ROOT:?}
binary=${WOR227_BINARY:?}
test -x "$binary"
case "$SLURM_JOB_NUM_NODES:$SLURM_NTASKS" in
  2:128|4:256) ;;
  *) echo "Expected 64 ranks per node on 2 or 4 nodes" >&2; exit 2 ;;
esac
job=$root/runs/n${SLURM_JOB_NUM_NODES}_r${SLURM_NTASKS}_${SLURM_JOB_ID}
mkdir -p "$job"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1

input=$base_root/source/inputs/radiation/athinput.nrfld_lis_performance_ideal_64
awk '/^<output2>/{exit} {print}' "$input" > "$job/input.template"
args=(mesh/nx1=256 mesh/nx2=256 mesh/nx3=256
  meshblock/nx1=32 meshblock/nx2=32 meshblock/nx3=32
  problem/dt=1e-5 nrfld/fgmres_restart=10
  nrfld/fgmres_max_iterations=300 time/nlim=20 time/tlim=1e60)
printf '%q ' "${args[@]}" > "$job/runtime.args"
printf 'source_commit=%s\nsrc_tree=%s\nrunner_commit=%s\njob_id=%s\nnodes=%s\nranks=%s\nntasks_per_node=64\nblock_size=32\nblocks_per_axis=8\ncells_per_axis=256\n' \
  "${WOR227_SOURCE_COMMIT:?}" "${WOR227_SRC_TREE:?}" \
  "${WOR227_RUNNER_COMMIT:?}" "$SLURM_JOB_ID" \
  "$SLURM_JOB_NUM_NODES" "$SLURM_NTASKS" > "$job/manifest.txt"
sha256sum "$root/scripts/run_3d_multinode_xd.sbatch" > "$job/runner.sha256"
sha256sum "$binary" > "$job/binary.sha256"
sha256sum "$input" > "$job/input.sha256"
sha256sum "$job/input.template" > "$job/effective_input.sha256"
cd "$job"
srun --mpi=pmi2 --cpu-bind=cores -N "$SLURM_JOB_NUM_NODES" -n "$SLURM_NTASKS" \
  --ntasks-per-node=64 "$binary" -i input.template "${args[@]}" \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
test "$(grep -c '^\[NR\] status=converged' stdout.log)" -ge 20
test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq "$SLURM_NTASKS"
sha256sum ./*.hst ./performance_rank*.json > "$job/output.sha256"
printf 'PASS\n' > "$job/complete"
