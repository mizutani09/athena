#!/usr/bin/env bash
# Sweep the number of post-Schur Jacobi correction passes for direct-face trial.
#SBATCH --job-name=w216_post_sweep
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/direct_post_sweep_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_DIRECT_FACE=1
study=/work/mizutaniks/wor216_feng_lambda_20261211
root="$study/direct_post_sweep_20261212"
binary="$study/source_direct_20261212/bin/athena"
mkdir -p "$root"
for problem in constant varcoeff10; do
  for post in 1 2 4 8; do
    out="$root/$problem/post$post"; mkdir -p "$out"
    python3 - "$study/highR_no_post_full_20261212/$problem.input.base" "$out/input.used" "$post" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
assert s.count('<nrfld>')==1
Path(sys.argv[2]).write_text(s.replace('<nrfld>',
    '<nrfld>\npost_schur_smooth = '+sys.argv[3]))
PY
    sha256sum "$binary" "$out/input.used" > "$out/hashes.txt"
    if /usr/bin/time -f 'wall_seconds=%e' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 \
        "$binary" -i "$out/input.used" -d "$out" >"$out/run.log" 2>&1; then
      echo 'returncode=0' > "$out/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$out/status.txt"; exit "$rc"
    fi
  done
done
