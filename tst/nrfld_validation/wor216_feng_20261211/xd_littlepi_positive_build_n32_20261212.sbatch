#!/usr/bin/env bash
# Experimental convex coarse-plane control; no publication source changes.
#SBATCH --job-name=w216_convex_n32
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_feng_lambda_20261211/convex_build_n32_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
study=/work/mizutaniks/wor216_feng_lambda_20261211
source="$study/source_positive_20261212"
if [[ ! -d $source ]]; then
  cp -a "$study/source_direct_20261212" "$source"
fi
cp "$study/positive_coarse_tangent_header_20261212.hpp" \
  "$source/src/utils/nrfld_face_reconstruction.hpp"
cd "$source"
make -j8
sha256sum src/utils/nrfld_face_reconstruction.hpp bin/athena > "$study/convex_binary_hashes_20261212.txt"
root="$study/littlepi_positive_n32_outer_20261212"
mkdir -p "$root"
cp "$study/error_focus_inputs_20261212/varcoeff10_outer_post0.in" "$root/input.used"
sha256sum "$root/input.used" "$source/bin/athena" > "$root/hashes.txt"
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
export ATHENA_WOR216_COARSE_TANGENT=1
export ATHENA_WOR216_POSITIVE_COARSE_TANGENT=1
env | grep -E '^(ATHENA_|OMP_)' | sort > "$root/environment.txt"
if /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$root/time.txt" \
  mpirun -outfile-pattern "$root/mpi-%r.log" -np 32 \
    "$source/bin/athena" -i "$root/input.used" -d "$root" >"$root/run.log" 2>&1; then
  echo 'returncode=0' > "$root/status.txt"
else
  rc=$?; echo "returncode=$rc" > "$root/status.txt"; exit "$rc"
fi
