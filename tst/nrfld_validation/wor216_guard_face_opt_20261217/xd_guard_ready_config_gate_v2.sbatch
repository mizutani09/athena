#!/usr/bin/env bash
# Validate guarded-mode post-smoothing default and unchanged normal default.
#SBATCH --job-name=w216_ready_gate
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=00:10:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/ready_gate_v2_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
root=/work/mizutaniks/wor216_multinode_20261216
src=$root/guard_ready_source
outroot=$root/guard_ready_config_gate_v2
mkdir -p "$outroot"
cd "$src"
make -j16
sha256sum bin/athena src/linear_solver/schur_linear_solver_driver.cpp \
  > "$outroot/source_binary.sha256"
template=$root/post_isolation/face_post0/input.used
for mode in off on; do
  if [[ "$mode" == on ]]; then export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1;
  else unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :; fi
  for config in implicit explicit; do
    out=$outroot/${mode}_${config}
    mkdir -p "$out"
    if [[ "$config" == implicit ]]; then
      sed '/^post_schur_smooth = /d' "$template" > "$out/input.used"
    elif [[ "$mode" == on ]]; then
      cp "$template" "$out/input.used"
    else
      sed 's/^post_schur_smooth = .*/post_schur_smooth = 16/' \
        "$template" > "$out/input.used"
    fi
    sha256sum "$out/input.used" > "$out/input.sha256"
    mpirun -outfile-pattern "$out/mpi-%r.log" -np 32 "$src/bin/athena" \
      -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
    if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
       ! grep -q 'cycle=12' "$out/mpi-0.log"; then exit 1; fi
    grep '\[SCHUR_DRIVER\]' "$out/mpi-0.log" > "$out/config.txt"
    echo returncode=0 > "$out/status.txt"
  done
done
