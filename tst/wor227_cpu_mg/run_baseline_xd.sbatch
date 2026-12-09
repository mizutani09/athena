#!/bin/bash
# Independent short CPU baseline. Submit from a staged, read-only source copy.
# Required: WOR227_ROOT, WOR227_CASE=gravity|fld, WOR227_SOURCE_COMMIT,
#           WOR227_SRC_TREE. Each job writes only to runs/<case>_<jobid>.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_cpu_base
set -euo pipefail

root=${WOR227_ROOT:?}
case_name=${WOR227_CASE:?}
source_commit=${WOR227_SOURCE_COMMIT:?}
src_tree=${WOR227_SRC_TREE:?}
job=$root/runs/${case_name}_${SLURM_JOB_ID}
mkdir -p "$job"/build "$job"/run
cp -a "$root"/source/. "$job"/build/

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
env | grep -E '^(ATHENA_|I_MPI_|OMP_)' | sort > "$job/environment.txt"
printf 'source_commit=%s\nsrc_tree=%s\ncase=%s\njob_id=%s\n' \
  "$source_commit" "$src_tree" "$case_name" "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$root/source/tst/wor227_cpu_mg/run_baseline_xd.sbatch" > "$job/runner.sha256"

if [[ $case_name == gravity ]]; then
  configure=(--prob=jeans --coord=cartesian --grav=mg -mpi
    --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3)
  input=$root/source/inputs/hydro/athinput.jeans_3d
  args=(mesh/nx1=64 mesh/nx2=32 mesh/nx3=32
    meshblock/nx1=8 meshblock/nx2=8 meshblock/nx3=8
    time/nlim=12 time/tlim=1e60
    output1/dt=-1 output1/dcycle=1 output2/dt=-1 output2/dcycle=0)
elif [[ $case_name == fld ]]; then
  configure=(--prob=nrfld_diff_amr_interface -nrmgfld -mpi
    --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3)
  input=$root/source/inputs/radiation/athinput.nrfld_diff_amr_interface
  args=(time/nlim=8 time/tlim=1e60
    output1/dt=-1 output1/dcycle=1)
else
  echo "Unknown WOR227_CASE: $case_name" >&2
  exit 2
fi

printf '%q ' "${configure[@]}" > "$job/configure.args"
printf '%q ' "${args[@]}" > "$job/runtime.args"
cp "$input" "$job/run/input.template"
sha256sum "$input" > "$job/input.sha256"
if [[ $case_name == gravity ]]; then
  sed -i '/^<output1>/a dcycle = 1' "$job/run/input.template"
  sed -i '/^<output2>/a dcycle = 0' "$job/run/input.template"
else
  sed -i '/^<output1>/a dt = -1' "$job/run/input.template"
fi
printf '\n<performance>\nenabled = true\nwarmup = 2\n' >> "$job/run/input.template"
sha256sum "$job/run/input.template" > "$job/effective_input.sha256"
cd "$job/build"
python3 configure.py "${configure[@]}" > "$job/configure.log" 2>&1
make -j8 > "$job/build.log" 2>&1
sha256sum bin/athena > "$job/binary.sha256"
binary=$job/build/bin/athena
cd "$job/run"
srun --mpi=pmi2 --cpu-bind=cores -N1 -n8 --ntasks-per-node=8 \
  "$binary" -i input.template "${args[@]}" > "$job/stdout.log" 2> "$job/stderr.log"
grep -q 'Terminating on cycle limit' "$job/stdout.log"
sha256sum ./*.hst ./performance_rank*.json > "$job/output.sha256"
printf 'PASS\n' > "$job/complete"
