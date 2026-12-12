#!/usr/bin/env bash
# One-step diagnostic of the opt-in direct 2C+2F face derivative.
#SBATCH --job-name=w216_direct_pilot
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/direct_pilot_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_DIRECT_FACE=1
export ATHENA_NRFLD_INTERFACE_LEDGER=1
study=/work/mizutaniks/wor216_feng_lambda_20261211
root="$study/direct_face_pilot_20261212"
binary="$study/source_direct_20261212/bin/athena"
mkdir -p "$root"
for problem in constant varcoeff10; do
  for post in 0 16; do
    out="$root/$problem/post$post"; mkdir -p "$out"
    python3 - "$study/highR_no_post_full_20261212/$problem.input.base" "$out/input.used" "$post" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
s=s.replace('nlim = 1000','nlim = 1')
s=s.replace('tlim = 0.0000003000000000000000','tlim = 0.0000000250000000000000')
s=s.replace('<nrfld>','<nrfld>\npost_schur_smooth = '+sys.argv[3]+'\ndiagnostic_verbosity = 1\nglobal_jacobian_check = true\nglobal_jacobian_iteration = 0')
# Avoid a second diagnostic_verbosity assignment in the same block.
s=s.replace('diagnostic_verbosity = 0\n','')
Path(sys.argv[2]).write_text(s)
PY
    sha256sum "$binary" "$out/input.used" > "$out/hashes.txt"
    printf '%s\n' 'source=f97ca7d94db69fee47ae5aec67e5a7f080590540' \
      'src_tree=bbd3938f223fecc9cb753dbf1e96811da6bb7589' >> "$out/hashes.txt"
    env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
    export ATHENA_NRFLD_FACE_LOG_PREFIX="$out/face_rank_"
    if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 \
        "$binary" -i "$out/input.used" -d "$out" >"$out/run.log" 2>&1; then
      echo 'returncode=0' > "$out/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$out/status.txt"; exit "$rc"
    fi
  done
done
