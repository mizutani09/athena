#!/usr/bin/env bash
# Matched high-R follow-up: isolate normal and tangent reconstruction.
# Uses the archived 2026-12-11 experimental binary and unchanged input.
#SBATCH --job-name=wor216_hiR_parts
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:25:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/followup_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_NRFLD_ENERGY_LEDGER=1
export ATHENA_NRFLD_INTERFACE_LEDGER=1
study=/work/mizutaniks/wor216_feng_lambda_20261211
root="$study/highR_followup_20261212"
binary="$study/source/bin/athena"
input="$study/variable_limiter_highR_n32/input.common"
mkdir -p "$root"
sha256sum "$binary" "$input" > "$root/hashes.txt"
printf '%s\n' 'source=3f174f33eb5e79ab9456d54a723815cd17ccd1a0' \
  'src_tree=da159524a78cb5730c4d584b5b90fdd929800ea9' >> "$root/hashes.txt"
status=0
for mode in current normal_only cellavg_pi fine_bilinear; do
  out="$root/$mode"
  mkdir -p "$out"
  cp "$input" "$out/input.used"
  unset ATHENA_WOR216_QUADRATIC_NORMAL ATHENA_WOR216_COARSE_TANGENT \
    ATHENA_WOR216_TANGENTIAL_BILINEAR ATHENA_WOR216_FENG_QIF_PI \
    ATHENA_WOR216_FENG_QIF_LAMBDA
  case "$mode" in
    current) ;;
    normal_only) export ATHENA_WOR216_QUADRATIC_NORMAL=1 ;;
    cellavg_pi)
      export ATHENA_WOR216_QUADRATIC_NORMAL=1
      export ATHENA_WOR216_COARSE_TANGENT=1 ;;
    fine_bilinear) export ATHENA_WOR216_TANGENTIAL_BILINEAR=1 ;;
  esac
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
  export ATHENA_NRFLD_FACE_LOG_PREFIX="$out/face_rank_"
  if mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 \
      "$binary" -i "$out/input.used" -d "$out" \
      >"$out/run.log" 2>&1; then
    echo 'returncode=0' > "$out/status.txt"
  else
    rc=$?
    echo "returncode=$rc" > "$out/status.txt"
    status=1
  fi
done
exit "$status"
