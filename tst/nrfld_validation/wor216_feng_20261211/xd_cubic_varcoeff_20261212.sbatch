#!/usr/bin/env bash
# Cubic-normal trial on archived smooth 10x and 100x opacity profiles.
#SBATCH --job-name=wor216_cubic_var
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:25:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/cubic_var_%j.log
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
root="$study/cubic_varcoeff_20261212"
binary="$study/source_cubic_20261212/bin/athena"
mkdir -p "$root"
sha256sum "$binary" > "$root/hashes.txt"
printf '%s\n' 'source=4f45ccfd834e88465ab25fb0c562023504a4f56e' \
  'src_tree=4b44050a8fb2ff951770d36901b95a92c82e7b55' >> "$root/hashes.txt"
status=0
for contrast in 10 100; do
  input="$study/variable_coeff${contrast}_main_n32/input.common"
  mkdir -p "$root/contrast${contrast}"
  sha256sum "$input" >> "$root/hashes.txt"
  pilot="$root/contrast${contrast}/pilot"
  mkdir -p "$pilot"
  python3 - "$input" "$pilot/input.used" <<'PY'
from pathlib import Path
import sys
text=Path(sys.argv[1]).read_text()
for old,new in [('tlim = 0.0030000000000000001',
                 'tlim = 0.00025000000000000001'),
                ('nlim = 1000','nlim = 1')]:
    assert text.count(old)==1,(old,text.count(old))
    text=text.replace(old,new)
Path(sys.argv[2]).write_text(text)
PY
  export ATHENA_WOR216_CUBIC_NORMAL=1
  export ATHENA_NRFLD_FACE_LOG_PREFIX="$pilot/face_rank_"
  if ! mpirun -outfile-pattern "$pilot/mpi-%r.log" -np 32 \
      "$binary" -i "$pilot/input.used" -d "$pilot" \
      >"$pilot/run.log" 2>&1; then
    echo 'returncode=1' > "$pilot/status.txt"
    status=1
    continue
  fi
  echo 'returncode=0' > "$pilot/status.txt"
  for mode in current cubic; do
    out="$root/contrast${contrast}/$mode"
    mkdir -p "$out"
    cp "$input" "$out/input.used"
    unset ATHENA_WOR216_CUBIC_NORMAL
    if [[ "$mode" == cubic ]]; then export ATHENA_WOR216_CUBIC_NORMAL=1; fi
    export ATHENA_NRFLD_FACE_LOG_PREFIX="$out/face_rank_"
    env | grep -E '^(ATHENA_|OMP_)' | sort > "$out/environment.txt"
    if mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 \
        "$binary" -i "$out/input.used" -d "$out" >"$out/run.log" 2>&1; then
      echo 'returncode=0' > "$out/status.txt"
    else
      rc=$?
      echo "returncode=$rc" > "$out/status.txt"
      status=1
    fi
  done
done
exit "$status"
