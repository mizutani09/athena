#!/usr/bin/env bash
# Supplemental fixed-AMR solver wall comparison; uninstrumented verified binary.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor221_amr_timing
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor221_amr_timing_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
binary=$root/output/wor221_amr_job359805/build_source/bin/athena
input=$root/inputs/wor221_amr_n64_base.input
run=$root/output/wor221_amr_timing_job${SLURM_JOB_ID}
test -x "$binary"
test -s "$input"
mkdir "$run"
cp "$0" "$run/job_script.sbatch"
sha256sum "$binary" "$input" > "$run/binary_input.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
for repeat in 1 2 3 4 5; do
  for label in fgmres_none fgmres_mg mg; do
    case_dir=$run/${repeat}_${label}
    mkdir "$case_dir" "$case_dir/output"
    cp "$input" "$case_dir/input.used"
    if [ "$label" = fgmres_none ]; then
      sed -i '/^linear_solver = fgmres$/a linear_preconditioner = none' "$case_dir/input.used"
      opts=(nrfld/linear_solver=fgmres)
    elif [ "$label" = fgmres_mg ]; then
      sed -i '/^linear_solver = fgmres$/a linear_preconditioner = mg_vcycle' "$case_dir/input.used"
      opts=(nrfld/linear_solver=fgmres)
    else
      opts=(nrfld/linear_solver=mg)
    fi
    printf '\n<performance>\nenabled = true\nwarmup = 1\n' >> "$case_dir/input.used"
    opts+=(time/nlim=11 time/tlim=1.0e99 output1/dcycle=1000000
      output2/dcycle=-1)
    printf '%s\n' "${opts[@]}" > "$case_dir/cli_options.txt"
    sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
    cd "$case_dir"
    date -Ins > start.txt
    /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
      -i input.used -d output "${opts[@]}" > stdout.log 2> stderr.log
    date -Ins > end.txt
    grep -q 'Terminating on cycle limit' stdout.log
    ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
    test "$(find output -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq 8
    date -Ins > complete.txt
  done
done
date -Ins > "$run/complete.txt"
