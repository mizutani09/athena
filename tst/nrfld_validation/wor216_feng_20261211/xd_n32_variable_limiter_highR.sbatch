#!/usr/bin/env bash
#SBATCH --job-name=wor216_varlimiter_hiR
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/batch_%j.log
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
pilot="$study/variable_limiter_highR_n32"
mkdir -p "$pilot"
python3 - "$study/n32_current_control/input.used" "$pilot/input.common" <<'PY'
from pathlib import Path
import sys
text=Path(sys.argv[1]).read_text()
for old,new in (('fixed_flux_limiter = true','fixed_flux_limiter = false'),
                ('erad_amplitude = 0.05','erad_amplitude = 0.5'),
                ('const_opacity = 4.0','const_opacity = 0.0004'),
                ('tlim = 0.0030000000000000001','tlim = 0.0000003000000000000000'),
                ('verification_fixed_dt = 0.00025000000000000001',
                 'verification_fixed_dt = 0.000000025000000000000001')):
    if text.count(old)!=1:raise ValueError(f'expected one {old!r}')
    text=text.replace(old,new)
Path(sys.argv[2]).write_text(text)
PY
sha256sum "$pilot/input.common" "$study/source/bin/athena" > "$pilot/hashes.txt"
printf '%s\n' 'source=611e5c2dc161bef8daf4ef5bc0ff79076cf76d79' \
  'src_tree=0b7f5c7e76deb0e654b5a7e11d7eac45d7a149c7' >> "$pilot/hashes.txt"
status=0
for mode in current littlepi qif_pi qif_lambda; do
  out="$pilot/$mode"
  mkdir -p "$out"
  cp "$pilot/input.common" "$out/input.used"
  unset ATHENA_WOR216_COARSE_TANGENT ATHENA_WOR216_FENG_QIF_PI ATHENA_WOR216_FENG_QIF_LAMBDA
  case "$mode" in
    littlepi) export ATHENA_WOR216_COARSE_TANGENT=1 ;;
    qif_pi) export ATHENA_WOR216_FENG_QIF_PI=1 ;;
    qif_lambda) export ATHENA_WOR216_FENG_QIF_LAMBDA=1 ;;
  esac
  export ATHENA_NRFLD_FACE_LOG_PREFIX="$out/face_rank_"
  if mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 \
     "$study/source/bin/athena" -i "$out/input.used" -d "$out" \
     >"$out/run.log" 2>&1; then
    echo 'returncode=0' > "$out/status.txt"
  else
    rc=$?
    echo "returncode=$rc" > "$out/status.txt"
    status=1
  fi
done
exit "$status"
