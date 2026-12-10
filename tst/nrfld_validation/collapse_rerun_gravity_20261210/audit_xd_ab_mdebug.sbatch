#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=collapse_grav_c5
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/c5-audit-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
cd "$root"
mpiicpx -O2 -std=c++11 \
  -I/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/include \
  collapse_gravity_audit_hdf5.cpp \
  -L/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/lib \
  -Wl,-rpath,/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/lib \
  -lhdf5 -o collapse_gravity_audit_c5
sha256sum collapse_gravity_audit_hdf5.cpp collapse_gravity_audit_c5 \
  baseline/output/collapse_rotmhd_table.prim.00002.athdf \
  fixed8/output/collapse_rotmhd_table.prim.00002.athdf \
  mporder4/output/collapse_rotmhd_table.prim.00002.athdf > c5_audit_hashes.txt
scontrol show job "$SLURM_JOB_ID" > c5_audit_job.txt
./collapse_gravity_audit_c5 \
  baseline/output/collapse_rotmhd_table.prim.00002.athdf \
  fixed8/output/collapse_rotmhd_table.prim.00002.athdf \
  mporder4/output/collapse_rotmhd_table.prim.00002.athdf \
  > c5_gravity_audit.csv
