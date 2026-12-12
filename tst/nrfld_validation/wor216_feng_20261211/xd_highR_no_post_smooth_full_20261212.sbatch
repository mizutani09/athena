#!/usr/bin/env bash
#SBATCH --job-name=wor216_no_post_full
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/highR_no_post_full_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
study=/work/mizutaniks/wor216_feng_lambda_20261211
root="$study/highR_no_post_full_20261212"
binary="$study/source_cubic_20261212/bin/athena"
mkdir -p "$root"
for problem in constant varcoeff10; do
  source_input="$root/$problem.input.base"
  input="$root/$problem.input.no_post"
  python3 - "$source_input" "$input" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
assert s.count('<nrfld>')==1
s=s.replace('<nrfld>','<nrfld>\npost_schur_smooth = 0')
Path(sys.argv[2]).write_text(s)
PY
  sha256sum "$binary" "$source_input" "$input" > "$root/$problem.hashes.txt"
  for mode in current cellavg_pi cubic; do
    out="$root/$problem/$mode"; mkdir -p "$out"; cp "$input" "$out/input.used"
    unset ATHENA_WOR216_QUADRATIC_NORMAL ATHENA_WOR216_COARSE_TANGENT ATHENA_WOR216_CUBIC_NORMAL
    if [[ "$mode" == cellavg_pi ]]; then
      export ATHENA_WOR216_QUADRATIC_NORMAL=1 ATHENA_WOR216_COARSE_TANGENT=1
    fi
    if [[ "$mode" == cubic ]]; then export ATHENA_WOR216_CUBIC_NORMAL=1; fi
    if mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 \
        "$binary" -i "$out/input.used" -d "$out" >"$out/run.log" 2>&1; then
      echo 'returncode=0' > "$out/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$out/status.txt"; exit "$rc"
    fi
  done
done
