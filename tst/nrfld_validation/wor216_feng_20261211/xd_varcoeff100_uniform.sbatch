#!/usr/bin/env bash
#SBATCH --job-name=wor216_varcoeff100_uni
#SBATCH --partition=M-test-a
#SBATCH --nodes=4
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:25:00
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
study=/work/mizutaniks/wor216_feng_lambda_20261211
root="$study/variable_coeff100_uniform"
mkdir -p "$root"
for n in 32 64 128; do
  out="$root/n$n"
  mkdir -p "$out"
  python3 - "$study/variable_coeff100_main_n32/input.common" "$out/input.used" "$n" <<'PY'
from pathlib import Path
import sys
text=Path(sys.argv[1]).read_text()
n=int(sys.argv[3])
replacements=(('problem_id = m1_1_1_l1_1p75_1p75_s1_n32_smr_on',f'problem_id = wor216_varcoeff100_uniform_n{n}'),
              ('refinement = static','refinement = none'),
              ('nx1 = 32',f'nx1 = {n}'),
              ('nx2 = 56',f'nx2 = {n*7//4}'),
              ('nx3 = 56',f'nx3 = {n*7//4}'))
for old,new in replacements:
    if text.count(old)!=1:raise ValueError(f'expected one {old!r}')
    text=text.replace(old,new)
Path(sys.argv[2]).write_text(text)
PY
  sha256sum "$out/input.used" "$study/source/bin/athena" > "$out/hashes.txt"
  printf '%s\n' 'source=3f174f33eb5e79ab9456d54a723815cd17ccd1a0' \
    'src_tree=da159524a78cb5730c4d584b5b90fdd929800ea9' >> "$out/hashes.txt"
  if [[ "$n" == 128 ]]; then ranks=128; else ranks=32; fi
  if mpirun -outfile-pattern "$out/mpi-%r.log" -np "$ranks" \
       "$study/source/bin/athena" -i "$out/input.used" -d "$out" \
       >"$out/run.log" 2>&1; then
    echo 'returncode=0' > "$out/status.txt"
  else
    rc=$?
    echo "returncode=$rc" > "$out/status.txt"
    exit "$rc"
  fi
done
