#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=c1490_tangent_build
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/c1490_gate/raw_tangent_probe/build-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/c1490_gate/raw_tangent_probe
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
cd "$root"
cp -a source source_baseline
cp original_NRFLD.cpp source_baseline/src/nr_multigrid/NRFLD.cpp
{
  date -Is
  echo 'source_commit=f173246c045a6bab40d7fb602157be3df23f40e0'
  sha256sum source/src/nr_multigrid/NRFLD.cpp original_NRFLD.cpp
  module list 2>&1
  scontrol show job "$SLURM_JOB_ID"
} > provenance_build.txt
for variant in source_baseline source; do
  make -C "$variant" -j 16 > "$root/build_${variant}.log" 2>&1
  cp "$variant/bin/athena" "$root/athena_${variant}"
  sha256sum "$root/athena_${variant}" >> provenance_build.txt
done
echo 'PASS both binaries built' > status_build.txt
