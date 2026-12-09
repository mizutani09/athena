#!/usr/bin/env bash
# One-step limiter-active variable-opacity fixed-AMR solver control.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor221_varstress
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor221_varstress_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
binary=$root/output/wor221_amr_job359805/build_source/bin/athena
input=$root/inputs/wor221_varcoeff_stress.input
run=$root/output/wor221_varcoeff_stress_job${SLURM_JOB_ID}
test -x "$binary"
test -s "$input"
mkdir "$run"
cp "$0" "$run/job_script.sbatch"
sha256sum "$binary" "$input" > "$run/binary_input.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
for label in fgmres_none fgmres_mg mg; do
  case_dir=$run/$label
  mkdir "$case_dir" "$case_dir/output"
  cp "$input" "$case_dir/input.used"
  sed -i "s/^problem_id = wor221_varcoeff_stress$/problem_id = wor221_varstress_${label}/" \
    "$case_dir/input.used"
  if [ "$label" = fgmres_none ]; then
    sed -i '/^linear_solver = fgmres$/a linear_preconditioner = none' \
      "$case_dir/input.used"
    opts=(nrfld/linear_solver=fgmres)
  elif [ "$label" = fgmres_mg ]; then
    sed -i '/^linear_solver = fgmres$/a linear_preconditioner = mg_vcycle' \
      "$case_dir/input.used"
    opts=(nrfld/linear_solver=fgmres)
  else
    opts=(nrfld/linear_solver=mg)
  fi
  sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
  printf '%s\n' "${opts[@]}" > "$case_dir/cli_options.txt"
  cd "$case_dir"
  date -Ins > start.txt
  set +e
  /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
    -i input.used -d output "${opts[@]}" > stdout.log 2> stderr.log
  code=$?
  set -e
  date -Ins > end.txt
  printf 'exit_code=%s\n' "$code" > status.txt
  if [ "$code" -eq 0 ] && grep -q 'Terminating on cycle limit' stdout.log \
      && test -s "output/wor221_varstress_${label}.fields.00001.athdf"; then
    date -Ins > complete.txt
  fi
done
date -Ins > "$run/all_attempted.txt"
