#!/usr/bin/env bash
# One-step pilot: LP limiter + smooth 10x opacity contrast + fixed SMR.
#SBATCH --job-name=wor216_hiR_var_pilot
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:10:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/highR_varcoeff10_pilot_%j.log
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
root="$study/highR_varcoeff10_20261212/pilot"
mkdir -p "$root"
python3 - "$study/highR_varcoeff10_20261212/input.base" "$root/input.used" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
for a,b in [('tlim = 0.0000003000000000000000','tlim = 0.000000025000000000000001'),
            ('nlim = 1000','nlim = 1')]:
    assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
Path(sys.argv[2]).write_text(s)
PY
binary="$study/source_cubic_20261212/bin/athena"
sha256sum "$binary" "$root/input.used" > "$root/hashes.txt"
printf '%s\n' 'source=4f45ccfd834e88465ab25fb0c562023504a4f56e' \
  'src_tree=4b44050a8fb2ff951770d36901b95a92c82e7b55' >> "$root/hashes.txt"
mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
  "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1
