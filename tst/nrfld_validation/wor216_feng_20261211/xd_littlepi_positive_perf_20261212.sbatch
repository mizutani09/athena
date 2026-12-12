#!/usr/bin/env bash
# Same-new-binary comparison, critical-rank main-loop wall, two repetitions.
#SBATCH --job-name=w216_convex_perf
#SBATCH --partition=M-test-a
#SBATCH --nodes=4
#SBATCH --ntasks=128
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/convex_perf_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_COARSE_TANGENT=1
unset ATHENA_WOR216_QUADRATIC_NORMAL || :
study=/work/mizutaniks/wor216_feng_lambda_20261211
binary="$study/source_positive_20261212/bin/athena"
for replicate in 1 2; do
  if [[ $replicate == 1 ]]; then modes=(centered convex); else modes=(convex centered); fi
  for mode in "${modes[@]}"; do
    root="$study/littlepi_positive_perf_${mode}_rep${replicate}_20261212"
    mkdir -p "$root"
    cp "$study/error_focus_inputs_20261212/timing_littlepi_post0_mg2.in" "$root/input.used"
    printf '\n<performance>\nenabled = true\nwarmup = 2\n' >> "$root/input.used"
    sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
    if [[ $mode == convex ]]; then
      export ATHENA_WOR216_POSITIVE_COARSE_TANGENT=1
    else
      unset ATHENA_WOR216_POSITIVE_COARSE_TANGENT || :
    fi
    env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
    if /usr/bin/time -f 'wall_seconds=%e' -o "$root/time.txt" \
      mpirun -outfile-pattern "$root/mpi-%r.log" -np 128 \
        "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
      echo 'returncode=0' > "$root/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
    fi
  done
done
