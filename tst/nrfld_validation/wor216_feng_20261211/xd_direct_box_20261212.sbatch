#!/usr/bin/env bash
# 12-step x/y/z coarse-fine box control for direct-face stencil.
#SBATCH --job-name=w216_direct_box
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:20:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/direct_box_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_DIRECT_FACE=1
export ATHENA_NRFLD_ENERGY_LEDGER=1 ATHENA_NRFLD_INTERFACE_LEDGER=1
study=/work/mizutaniks/wor216_feng_lambda_20261211
root="$study/direct_box_20261212"
binary="$study/source_direct_20261212/bin/athena"
mkdir -p "$root"
python3 - "$study/highR_box_main_20261212/input.base" "$root/input.used" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
assert s.count('<nrfld>')==1
Path(sys.argv[2]).write_text(s.replace('<nrfld>', '<nrfld>\npost_schur_smooth = 0'))
PY
sha256sum "$binary" "$root/input.used" > "$root/hashes.txt"
export ATHENA_NRFLD_FACE_LOG_PREFIX="$root/face_rank_"
if /usr/bin/time -f 'wall_seconds=%e' -o "$root/time.txt" \
  mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
    "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
  echo 'returncode=0' > "$root/status.txt"
else
  rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
fi
