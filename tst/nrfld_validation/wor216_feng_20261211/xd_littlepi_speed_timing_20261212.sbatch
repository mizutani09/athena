#!/usr/bin/env bash
# Three independent no-HDF timing runs per configuration, exclusive nodes.
#SBATCH --job-name=w216_littlepi_time
#SBATCH --partition=M-test-a
#SBATCH --nodes=4
#SBATCH --ntasks=128
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/littlepi_timing_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
study=/work/mizutaniks/wor216_feng_lambda_20261211
binary="$study/source_direct_20261212/bin/athena"
for replicate in 1 2 3; do
  case $replicate in
    1) modes=(current_post0_mg2 littlepi_post0_mg2 cellavg_post0_mg2 littlepi_post16_mg2 littlepi_post0_mg1);;
    2) modes=(littlepi_post0_mg1 cellavg_post0_mg2 littlepi_post16_mg2 current_post0_mg2 littlepi_post0_mg2);;
    3) modes=(littlepi_post16_mg2 littlepi_post0_mg2 current_post0_mg2 littlepi_post0_mg1 cellavg_post0_mg2);;
  esac
  for mode in "${modes[@]}"; do
    root="$study/littlepi_timing_${mode}_rep${replicate}_20261212"
    input="$study/error_focus_inputs_20261212/timing_${mode}.in"
    mkdir -p "$root"; cp "$input" "$root/input.used"
    sha256sum "$binary" "$root/input.used" > "$root/hashes.txt"
    if [[ $mode == cellavg* ]]; then
      export ATHENA_WOR216_QUADRATIC_NORMAL=1 ATHENA_WOR216_COARSE_TANGENT=1
    elif [[ $mode == littlepi* ]]; then
      unset ATHENA_WOR216_QUADRATIC_NORMAL || :
      export ATHENA_WOR216_COARSE_TANGENT=1
    else
      unset ATHENA_WOR216_QUADRATIC_NORMAL ATHENA_WOR216_COARSE_TANGENT || :
    fi
    env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
    if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
      mpirun -outfile-pattern "$root/mpi-%r.log" -np 128 \
        "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
      echo 'returncode=0' > "$root/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
    fi
  done
done
