#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=collapse_grav_ab
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
binary=/work/mizutaniks/output/fld/collapse/wor124_collaborator_smoke_20261209/source/bin/athena
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
printf 'source=%s\nbinary=%s\nranks=%s\n' \
  "$(git -C /work/mizutaniks/output/fld/collapse/wor124_collaborator_smoke_20261209/source rev-parse HEAD)" \
  "$(sha256sum "$binary")" "$SLURM_NTASKS" > "$root/runtime.txt"
sha256sum "$root/data/eos/tomida_extended_nested.tab" \
  "$root/data/opacity/semenov_optab_extended_rho_m1p2.h5" >> "$root/runtime.txt"
for variant in baseline fixed8 mporder4; do
  cd "$root/$variant"
  mkdir -p output
  sha256sum athinput >> "$root/runtime.txt"
  echo "variant=$variant start=$(date -Is)" >> "$root/runtime.txt"
  mpirun -np "$SLURM_NTASKS" "$binary" -i athinput -d output > run.log 2>&1
  echo "variant=$variant end=$(date -Is)" >> "$root/runtime.txt"
done
