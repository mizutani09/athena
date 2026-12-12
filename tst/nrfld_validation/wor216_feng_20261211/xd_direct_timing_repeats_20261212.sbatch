#!/usr/bin/env bash
# Two more 12-step runs per method; together with job 363005 gives n=3.
# Timings include MPI startup and I/O and are indicative on a shared test node.
#SBATCH --job-name=w216_direct_timing
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/direct_timing_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
study=/work/mizutaniks/wor216_feng_lambda_20261211
root="$study/direct_timing_20261212"
binary="$study/source_direct_20261212/bin/athena"
mkdir -p "$root"
scontrol show job "$SLURM_JOB_ID" > "$root/job.txt"
lscpu > "$root/lscpu.txt"
sha256sum "$binary" > "$root/binary.sha256"
for rep in 2 3; do
  for problem in constant varcoeff10; do
    if [[ "$rep" == 2 ]]; then methods='direct cubic cellavg_pi current';
    else methods='current cellavg_pi cubic direct'; fi
    for method in $methods; do
      out="$root/$problem/rep$rep/$method"; mkdir -p "$out"
      cp "$study/highR_no_post_full_20261212/$problem.input.no_post" "$out/input.used"
      sha256sum "$out/input.used" > "$out/input.sha256"
      unset ATHENA_WOR216_QUADRATIC_NORMAL ATHENA_WOR216_COARSE_TANGENT \
        ATHENA_WOR216_CUBIC_NORMAL ATHENA_WOR216_DIRECT_FACE
      case "$method" in
        current) ;;
        cellavg_pi) export ATHENA_WOR216_QUADRATIC_NORMAL=1 ATHENA_WOR216_COARSE_TANGENT=1 ;;
        cubic) export ATHENA_WOR216_CUBIC_NORMAL=1 ;;
        direct) export ATHENA_WOR216_DIRECT_FACE=1 ;;
      esac
      env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
      if /usr/bin/time -f 'wall_seconds=%e' -o "$out/time.txt" \
        mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 \
          "$binary" -i "$out/input.used" -d "$out" >"$out/run.log" 2>&1; then
        echo 'returncode=0' > "$out/status.txt"
      else
        rc=$?; echo "returncode=$rc" > "$out/status.txt"; exit "$rc"
      fi
    done
  done
done
