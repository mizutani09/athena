#!/usr/bin/env bash
# Isolate negative weights in coarse tangent versus quadratic normal.
#SBATCH --job-name=w216_cube_isolate
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_central_cube_20261213/interface_pulse_isolate_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
study=/work/mizutaniks/wor216_central_cube_20261213
failed=0
for mode in littlepi normal_only; do
  root="$study/interface_pulse_${mode}"
  mkdir -p "$root"
  cp "$study/inputs/interface_pulse_cube10_smr32.in" "$root/input.used"
  sha256sum "$root/input.used" "$study/source/bin/athena" > "$root/hashes.txt"
  unset ATHENA_WOR216_COARSE_TANGENT ATHENA_WOR216_QUADRATIC_NORMAL || :
  if [[ $mode == littlepi ]]; then export ATHENA_WOR216_COARSE_TANGENT=1; fi
  if [[ $mode == normal_only ]]; then export ATHENA_WOR216_QUADRATIC_NORMAL=1; fi
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
  if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
    mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
      "$study/source/bin/athena" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
    echo 'returncode=0' > "$root/status.txt"
  else
    rc=$?; echo "returncode=$rc" > "$root/status.txt"; failed=1
  fi
done
exit "$failed"
