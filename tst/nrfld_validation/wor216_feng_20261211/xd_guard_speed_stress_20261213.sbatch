#!/usr/bin/env bash
#SBATCH --job-name=w216_speed_stress
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_guard_speed_20261213/stress_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_COARSE_TANGENT=1
export ATHENA_WOR216_QUADRATIC_NORMAL=1
export ATHENA_WOR216_GUARD_QUADRATIC_NORMAL=1
study=/work/mizutaniks/wor216_guard_speed_20261213
for case in face_in_w02 edge_on_w04 corner_in_w02 z_face_in_w04; do
  for mode in base both; do
    root="$study/stress_${case}_${mode}"
    mkdir -p "$root"
    cp "$study/inputs/$case.in" "$root/input.used"
    binary="$study/source_base/bin/athena"
    unset ATHENA_WOR216_FAST_GUARD_CACHE ATHENA_WOR216_FAST_FACE_MATVEC || :
    if [[ $mode == both ]]; then
      binary="$study/source_opt/bin/athena"
      export ATHENA_WOR216_FAST_GUARD_CACHE=1
      export ATHENA_WOR216_FAST_FACE_MATVEC=1
    fi
    sha256sum "$root/input.used" "$binary" > "$root/hashes.txt"
    env | grep -E '^(ATHENA_|OMP_|I_MPI_)' | sort > "$root/environment.txt"
    if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
      mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
        "$binary" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
      echo 'returncode=0' > "$root/status.txt"
    else
      rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
    fi
  done
done
