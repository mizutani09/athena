#!/usr/bin/env bash
#SBATCH --job-name=w216_gface3_check
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/guardface3_check_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_multinode_20261216
old=/work/mizutaniks/wor216_guard_jv_derivative_20261215
bin="$root/guardface3_source/bin/athena"
for case_name in jv coupled sharp; do
  if [[ "$case_name" == jv ]]; then input="$old/jv.in"; ranks=32; cycle=1;
  elif [[ "$case_name" == coupled ]]; then
    input=/work/mizutaniks/wor216_guard_highorder_20261214/dyn_adaptive_coupled/input.used
    ranks=112; cycle=12
  else
    input=/work/mizutaniks/wor216_guard_speed_20261213/inputs/sharp_cube10_smr64.in
    ranks=112; cycle=12
  fi
  out="$root/guardface3_check/$case_name"
  mkdir -p "$out"
  sed -E "s/^problem_id = .*/problem_id = w216_guardface3_$case_name/" \
    "$input" > "$out/input.used"
  sha256sum "$bin" "$out/input.used" > "$out/hashes.txt"
  /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
    mpirun -outfile-pattern "$out/mpi-%r.log" -np "$ranks" \
      "$bin" -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
  if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
     ! grep -q "cycle=$cycle" "$out/mpi-0.log"; then exit 1; fi
  echo returncode=0 > "$out/status.txt"
done
