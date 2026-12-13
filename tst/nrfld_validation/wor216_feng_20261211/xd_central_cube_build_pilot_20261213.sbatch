#!/usr/bin/env bash
# Verification-only pgen extension and one-step pilots on a shared debug node.
#SBATCH --job-name=w216_cube_pilot
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_central_cube_20261213/build_pilot_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
study=/work/mizutaniks/wor216_central_cube_20261213
source="$study/source"
if [[ ! -d $source ]]; then
  cp -a /work/mizutaniks/wor216_feng_lambda_20261211/source_positive_20261212 "$source"
fi
cp "$study/nrfld_diff_amr_interface.cpp" "$source/src/pgen/nrfld_diff_amr_interface.cpp"
cd "$source"
make -j8
sha256sum src/pgen/nrfld_diff_amr_interface.cpp src/utils/nrfld_face_reconstruction.hpp bin/athena > "$study/source_hashes.txt"
for spec in cube10:current cube10:cellavg sharp_cube10:cellavg constant:cellavg; do
  problem=${spec%%:*}; mode=${spec##*:}
  root="$study/pilot_${problem}_${mode}"
  mkdir -p "$root"
  cp "$study/inputs/${problem}_smr32_pilot.in" "$root/input.used"
  sha256sum "$root/input.used" "$source/bin/athena" > "$root/hashes.txt"
  if [[ $mode == cellavg ]]; then
    export ATHENA_WOR216_QUADRATIC_NORMAL=1 ATHENA_WOR216_COARSE_TANGENT=1
  else
    unset ATHENA_WOR216_QUADRATIC_NORMAL ATHENA_WOR216_COARSE_TANGENT || :
  fi
  env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
  if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
    mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
      "$source/bin/athena" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
    echo 'returncode=0' > "$root/status.txt"
  else
    rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
  fi
done
