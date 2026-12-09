#!/bin/bash
# Paired short CPU experiment. The trial source and baseline binaries live in
# separate, immutable staging directories. Runs use independent output dirs.
# Required: WOR227_BASE_ROOT, WOR227_TRIAL_ROOT, WOR227_CASE=gravity|fld,
# WOR227_BASE_JOB, WOR227_TRIAL_COMMIT, WOR227_TRIAL_SRC_TREE.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_mg_ab
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
trial_root=${WOR227_TRIAL_ROOT:?}
case_name=${WOR227_CASE:?}
base_job=${WOR227_BASE_JOB:?}
trial_commit=${WOR227_TRIAL_COMMIT:?}
trial_src_tree=${WOR227_TRIAL_SRC_TREE:?}
job=$trial_root/runs/${case_name}_${SLURM_JOB_ID}
mkdir -p "$job/build" "$job/runs"
cp -a "$trial_root/source/." "$job/build/"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
env | grep -E '^(ATHENA_|I_MPI_|OMP_)' | sort > "$job/environment.txt"
printf 'base_job=%s\ntrial_commit=%s\ntrial_src_tree=%s\ncase=%s\njob_id=%s\n' \
  "$base_job" "$trial_commit" "$trial_src_tree" "$case_name" "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$trial_root/source/tst/wor227_cpu_mg/run_ab_xd.sbatch" > "$job/runner.sha256"

if [[ $case_name == gravity ]]; then
  configure=(--prob=jeans --coord=cartesian --grav=mg -mpi
    --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3)
elif [[ $case_name == fld ]]; then
  configure=(--prob=nrfld_diff_amr_interface -nrmgfld -mpi
    --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3)
else
  echo "Unknown WOR227_CASE: $case_name" >&2
  exit 2
fi
printf '%q ' "${configure[@]}" > "$job/configure.args"
cd "$job/build"
python3 configure.py "${configure[@]}" > "$job/configure.log" 2>&1
make -j8 > "$job/build.log" 2>&1
trial_bin=$job/build/bin/athena
base_dir=$base_root/runs/${case_name}_${base_job}
base_bin=$base_dir/build/bin/athena
test -x "$base_bin"
sha256sum "$trial_bin" > "$job/trial_binary.sha256"
sha256sum "$base_bin" > "$job/base_binary.sha256"
input=$base_dir/run/input.template
test -f "$input"
sha256sum "$input" > "$job/input.sha256"
cp "$base_dir/runtime.args" "$job/base_runtime.args"

if [[ $case_name == gravity ]]; then
  args=(mesh/nx1=64 mesh/nx2=32 mesh/nx3=32
    meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8
    time/nlim=12 time/tlim=1e60
    output1/dt=-1 output1/dcycle=1 output2/dt=-1 output2/dcycle=0)
else
  args=(time/nlim=8 time/tlim=1e60
    output1/dt=-1 output1/dcycle=1)
fi
printf '%q ' "${args[@]}" > "$job/runtime.args"
cmp "$job/base_runtime.args" "$job/runtime.args"

for label in A1 B1 B2 A2; do
  run_dir=$job/runs/$label
  mkdir -p "$run_dir"
  cp "$input" "$run_dir/input.template"
  if [[ $label == A* ]]; then binary=$base_bin; else binary=$trial_bin; fi
  cd "$run_dir"
  srun --mpi=pmi2 --cpu-bind=cores -N1 -n8 --ntasks-per-node=8 \
    "$binary" -i input.template "${args[@]}" > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq 8
  sha256sum ./*.hst ./performance_rank*.json > output.sha256
done

cmp -s "$job/runs/A1/"*.hst "$job/runs/B1/"*.hst \
  && printf 'identical\n' > "$job/hst_compare.txt" \
  || printf 'different; inspect numerical tolerance\n' > "$job/hst_compare.txt"
printf 'PASS\n' > "$job/complete"
