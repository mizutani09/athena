#!/usr/bin/env bash
# Five paired, uninstrumented repeats of the same one-step Gaussian problem.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor221_perf
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor221_perf_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
binary=$root/output/wor222_build_pilot_job359756/build_source/bin/athena
run=$root/output/wor221_perf_job${SLURM_JOB_ID}
test -x "$binary"
mkdir "$run"
cp "$0" "$run/job_script.sbatch"
sha256sum "$binary" > "$run/binary.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
for repeat in 1 2 3 4 5; do
  for label in fgmres_none fgmres_mg mg; do
    case_dir=$run/${repeat}_$label
    mkdir "$case_dir" "$case_dir/output"
    cp "$root/inputs/wor221_uniform_q16_exact.input" "$case_dir/input.used"
    printf '\n<performance>\nenabled = true\nwarmup = 0\n' >> "$case_dir/input.used"
    if [ "$label" = mg ]; then
      sed -i '/^linear_preconditioner = /d' "$case_dir/input.used"
    fi
    sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
    if [ "$label" = fgmres_none ]; then
      opts=(nrfld/linear_solver=fgmres nrfld/linear_preconditioner=none)
    elif [ "$label" = fgmres_mg ]; then
      opts=(nrfld/linear_solver=fgmres nrfld/linear_preconditioner=mg_vcycle)
    else
      opts=(nrfld/linear_solver=mg nrfld/threshold=1e-10 nrfld/diagnostic_verbosity=1)
    fi
    printf '%s\n' "${opts[@]}" > "$case_dir/cli_options.txt"
    cd "$case_dir"
    /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
      -i input.used -d output "${opts[@]}" > stdout.log 2> stderr.log
    grep -q 'Terminating on cycle limit' stdout.log
    test -s output/performance_rank0.json
    test -s output/wor222_gaussian.uov_x_slice.00001.athdf
    date -Ins > complete.txt
  done
done
date -Ins > "$run/complete.txt"
