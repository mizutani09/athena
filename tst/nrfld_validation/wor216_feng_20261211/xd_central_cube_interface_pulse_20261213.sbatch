#!/usr/bin/env bash
# Positivity stress: narrow 3-D pulse adjacent to the x coarse-fine interface.
#SBATCH --job-name=w216_cube_pos
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_central_cube_20261213/interface_pulse_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
study=/work/mizutaniks/wor216_central_cube_20261213
source_root="$study/source"
cp "$study/nrfld_diff_amr_interface_stress.cpp" "$source_root/src/pgen/nrfld_diff_amr_interface.cpp"
cd "$source_root"
make -j8
sha256sum src/pgen/nrfld_diff_amr_interface.cpp src/utils/nrfld_face_reconstruction.hpp bin/athena > "$study/source_hashes_stress.txt"
for mode in current cellavg; do
  root="$study/interface_pulse_${mode}"
  mkdir -p "$root"
  cp "$study/inputs/interface_pulse_cube10_smr32.in" "$root/input.used"
  sha256sum "$root/input.used" "$source_root/bin/athena" > "$root/hashes.txt"
  unset ATHENA_WOR216_COARSE_TANGENT ATHENA_WOR216_QUADRATIC_NORMAL || :
  if [[ $mode == cellavg ]]; then
    export ATHENA_WOR216_COARSE_TANGENT=1 ATHENA_WOR216_QUADRATIC_NORMAL=1
  fi
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
  if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
    mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
      "$source_root/bin/athena" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
    echo 'returncode=0' > "$root/status.txt"
  else
    rc=$?; echo "returncode=$rc" > "$root/status.txt"
  fi
done
