#!/usr/bin/env bash
# Eleven missing Gaussian fixed-q cases. Nx512 endpoints are existing WOR-222 data.
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor228_fixedq
#SBATCH --output=/work/mizutaniks/wor228_gaussian_20261209/fixedq_extension/jobs/fixedq_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor228_gaussian_20261209/fixedq_extension
baseline=/work/mizutaniks/wor221_226_20261209/output/wor222_sweep_job359771
binary=$baseline/build_source/bin/athena
run=$root/output/fixedq_job${SLURM_JOB_ID}
mkdir -p "$run"
cp "$0" "$run/job_script.sbatch"
cp "$root/inputs/manifest.csv" "$run/manifest.csv"
cp "$baseline/binary.sha256" "$run/binary.sha256"
sha256sum -c "$run/binary.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
for q in 0p25 1 2; do
  case "$q" in
    0p25|1) resolutions='32 64 128 256' ;;
    2) resolutions='64 128 256' ;;
  esac
  for n in $resolutions; do
    label=nx${n}_q${q}
    case_dir=$run/case_$label
    mkdir -p "$case_dir/output"
    cp "$root/inputs/$label.input" "$case_dir/input.used"
    sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
    ranks=8
    if [[ "$n" == 32 ]]; then ranks=4; fi
    cd "$case_dir"
    /usr/bin/time -v -o resources.txt mpirun -np "$ranks" "$binary" \
      -i input.used -d output > stdout.log 2> stderr.log
    grep -q 'Terminating on cycle limit' stdout.log
    ! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
    test -s output/wor222_gaussian.uov_x_slice.00001.athdf
    date -Ins > complete.txt
  done
done
date -Ins > "$run/complete.txt"
