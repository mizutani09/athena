#!/usr/bin/env bash
# Full-node paired timing, existing PerformanceTimer, 5 warmup + 55 steps.
#SBATCH --job-name=w216_solver_ab
#SBATCH --partition=P-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=2
#SBATCH --mem=450G
#SBATCH --time=00:20:00
#SBATCH --output=/work/mizutaniks/wor216_guard_jv_derivative_20261215/solver_ab_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
root=/work/mizutaniks/wor216_guard_jv_derivative_20261215
outroot=$root/solver_ab_v2
mkdir -p "$outroot"
input=/work/mizutaniks/wor216_guard_integration_20261215/release_speed60/input.used
binary=$root/source_flagfast/bin/athena
perf_input=$outroot/performance.input
cp "$input" "$perf_input"
printf '\n<performance>\nenabled = true\nwarmup = 5\n' >> "$perf_input"
sha256sum "$binary" "$input" "$perf_input" > "$outroot/hashes.txt"
scontrol show job "$SLURM_JOB_ID" > "$outroot/slurm_job.txt"
for rep in 1 2 3; do
  if [[ $rep == 2 ]]; then order='guard default'; else order='default guard'; fi
  for mode in $order; do
    out=$outroot/${mode}_${rep}
    mkdir -p "$out"
    if [[ $mode == guard ]]; then
      export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
    else
      unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :
    fi
    env | grep -E '^(ATHENA_|OMP_|I_MPI_PIN)' | sort > "$out/environment.txt"
    cd "$out"
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 112 "$binary" \
      -i "$perf_input" -d "$out" \
      > "$out/run.log" 2>&1
    cd "$root"
    if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
       ! grep -q 'cycle=60' "$out/mpi-0.log" || \
       [[ $(find "$out" -maxdepth 1 -name 'performance_rank*.json' | wc -l) -ne 112 ]]; then
      exit 1
    fi
    echo returncode=0 > "$out/status.txt"
  done
done
