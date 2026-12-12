#!/usr/bin/env bash
# Exploratory MG preconditioner work/iteration tradeoff, direct-face/post0 only.
#SBATCH --job-name=w216_mg_sweep
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/direct_mg_sweep_%j.log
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
root="$study/direct_mg_sweep_20261212"
binary="$study/source_direct_20261212/bin/athena"
mkdir -p "$root"
sha256sum "$binary" > "$root/binary.sha256"
for problem in constant varcoeff10; do
  for smooth in 0 1; do
    out="$root/$problem/mg${smooth}x${smooth}"; mkdir -p "$out"
    python3 - "$study/highR_no_post_full_20261212/$problem.input.no_post" "$out/input.used" "$smooth" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
assert s.count('npresmooth = 2')==1 and s.count('npostsmooth = 2')==1
s=s.replace('npresmooth = 2','npresmooth = '+sys.argv[3])
s=s.replace('npostsmooth = 2','npostsmooth = '+sys.argv[3])
Path(sys.argv[2]).write_text(s)
PY
    sha256sum "$out/input.used" > "$out/input.sha256"
    if /usr/bin/time -f 'wall_seconds=%e' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 \
        "$binary" -i "$out/input.used" -d "$out" >"$out/run.log" 2>&1; then
      echo 'returncode=0' > "$out/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$out/status.txt"
    fi
  done
done
