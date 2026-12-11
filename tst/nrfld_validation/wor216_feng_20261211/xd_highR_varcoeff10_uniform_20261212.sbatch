#!/usr/bin/env bash
# Independent uniform N32/N64/N128 numerical reference for LP+10x opacity.
#SBATCH --job-name=wor216_hiR_var_uniform
#SBATCH --partition=M-test-a
#SBATCH --nodes=4
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/highR_varcoeff10_uniform_%j.log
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
root="$study/highR_varcoeff10_20261212/uniform"
binary="$study/source_cubic_20261212/bin/athena"
input="$study/highR_varcoeff10_20261212/input.base"
mkdir -p "$root"
sha256sum "$binary" "$input" > "$root/hashes.txt"
printf '%s\n' 'source=4f45ccfd834e88465ab25fb0c562023504a4f56e' \
  'src_tree=4b44050a8fb2ff951770d36901b95a92c82e7b55' >> "$root/hashes.txt"
for n in 32 64 128; do
  out="$root/n$n"
  mkdir -p "$out"
  python3 - "$input" "$out/input.used" "$n" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text();n=int(sys.argv[3])
for a,b in [('problem_id = wor216_highR_varcoeff10_n32_smr',
             f'problem_id = wor216_highR_varcoeff10_n{n}_uniform'),
            ('refinement = static','refinement = none'),
            ('nx1 = 32',f'nx1 = {n}'),
            ('nx2 = 56',f'nx2 = {n*7//4}'),
            ('nx3 = 56',f'nx3 = {n*7//4}')]:
    assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
Path(sys.argv[2]).write_text(s)
PY
  if [[ "$n" == 128 ]]; then ranks=128; else ranks=32; fi
  if mpirun -outfile-pattern "$out/mpi-%r.log" -np "$ranks" \
      "$binary" -i "$out/input.used" -d "$out" >"$out/run.log" 2>&1; then
    echo 'returncode=0' > "$out/status.txt"
  else
    rc=$?
    echo "returncode=$rc" > "$out/status.txt"
    exit "$rc"
  fi
done
