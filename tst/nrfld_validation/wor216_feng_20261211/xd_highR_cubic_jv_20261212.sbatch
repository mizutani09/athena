#!/usr/bin/env bash
# One-step finite-difference Jacobian-vector audit of cubic trial.
#SBATCH --job-name=wor216_cubic_jv
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:10:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/cubic_jv_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_CUBIC_NORMAL=1
study=/work/mizutaniks/wor216_feng_lambda_20261211
root="$study/highR_cubic_20261212/jv"
binary="$study/source_cubic_20261212/bin/athena"
mkdir -p "$root"
python3 - "$study/highR_cubic_20261212/pilot/input.used" "$root/input.used" <<'PY'
from pathlib import Path
import sys
text=Path(sys.argv[1]).read_text()
assert text.count('<nrfld>')==1
text=text.replace('<nrfld>','<nrfld>\nglobal_jacobian_check = true\nglobal_jacobian_iteration = 0')
Path(sys.argv[2]).write_text(text)
PY
sha256sum "$binary" "$root/input.used" > "$root/hashes.txt"
printf '%s\n' 'source=4f45ccfd834e88465ab25fb0c562023504a4f56e' \
  'src_tree=4b44050a8fb2ff951770d36901b95a92c82e7b55' >> "$root/hashes.txt"
env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
  "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1
