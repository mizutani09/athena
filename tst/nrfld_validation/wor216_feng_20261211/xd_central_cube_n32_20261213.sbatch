#!/usr/bin/env bash
# Central cubic SMR, root N32, plus uniform N64 controls; verification only.
#SBATCH --job-name=w216_cube_n32
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_central_cube_20261213/n32_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_NRFLD_ENERGY_LEDGER=1
export ATHENA_NRFLD_INTERFACE_LEDGER=1
study=/work/mizutaniks/wor216_central_cube_20261213
binary="$study/source/bin/athena"
failed=0
for problem in constant cube10 sharp_cube10; do
  for mode in current littlepi cellavg uniform; do
    if [[ $mode == uniform ]]; then grid=uniform64; else grid=smr32; fi
    root="$study/main_${problem}_${grid}_${mode}"
    mkdir -p "$root"
    cp "$study/inputs/${problem}_${grid}.in" "$root/input.used"
    sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
    unset ATHENA_WOR216_QUADRATIC_NORMAL ATHENA_WOR216_COARSE_TANGENT || :
    if [[ $mode == littlepi ]]; then export ATHENA_WOR216_COARSE_TANGENT=1; fi
    if [[ $mode == cellavg ]]; then
      export ATHENA_WOR216_COARSE_TANGENT=1 ATHENA_WOR216_QUADRATIC_NORMAL=1
    fi
    env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
    if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
      mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
        "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
      echo 'returncode=0' > "$root/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$root/status.txt"; failed=1
    fi
  done
done
exit "$failed"
