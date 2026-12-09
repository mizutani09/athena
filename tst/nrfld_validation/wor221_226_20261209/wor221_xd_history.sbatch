#!/usr/bin/env bash
# Per-iteration true residual and correction vectors; diagnostic overhead excluded from timings.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor221_history
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor221_history_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
source_root=/work/mizutaniks/wor218_n8192_20261209/source
run=$root/output/wor221_history_job${SLURM_JOB_ID}
mkdir "$run" "$run/build_source"
cp -a "$source_root/configure.py" "$source_root/Makefile.in" "$source_root/src" "$run/build_source/"
cp "$0" "$run/job_script.sbatch"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
sha256sum "$run/build_source/src/linear_solver/schur_native_fgmres.cpp" > "$run/base_source.sha256"
/home/mizutaniks/.conda/envs/py311env/bin/python "$root/jobs/wor221_instrument_history.py" \
  "$run/build_source/src/linear_solver/schur_native_fgmres.cpp" > "$run/diagnostic_source.sha256"
cd "$run/build_source"
/home/mizutaniks/.conda/envs/py311env/bin/python configure.py \
  --prob=nrfld_diff -nrmgfld -hdf5 -h5double -mpi --cflag=-O3 \
  > "$run/configure.log" 2>&1
make -j8 > "$run/build.log" 2>&1
binary=$run/build_source/bin/athena
sha256sum "$binary" > "$run/binary.sha256"
for label in reference fgmres_none fgmres_mg; do
  case_dir=$run/$label
  mkdir "$case_dir" "$case_dir/output" "$case_dir/history"
  cp "$root/inputs/wor221_uniform_q16_exact.input" "$case_dir/input.used"
  sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
  if [ "$label" = reference ]; then
    opts=(nrfld/linear_solver=fgmres nrfld/linear_preconditioner=mg_vcycle \
      nrfld/fgmres_threshold=1e-12)
  elif [ "$label" = fgmres_none ]; then
    opts=(nrfld/linear_solver=fgmres nrfld/linear_preconditioner=none)
  else
    opts=(nrfld/linear_solver=fgmres nrfld/linear_preconditioner=mg_vcycle)
  fi
  printf '%s\n' "${opts[@]}" > "$case_dir/cli_options.txt"
  cd "$case_dir"
  export ATHENA_WOR221_HISTORY_DIR="$case_dir/history"
  /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
    -i input.used -d output "${opts[@]}" > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  test -s output/wor222_gaussian.uov_x_slice.00001.athdf
  date -Ins > complete.txt
done
date -Ins > "$run/complete.txt"
