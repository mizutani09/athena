#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=collapse_grav_mid
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/mid-audit-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
base=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/secondcollapse_2000K_20261204/long_chain/output
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
cd "$root"
hdfs=(
  "$base/collapse_to_2000K.prim.00502.athdf"
  "$base/collapse_to_2000K.prim.00545.athdf"
  "$base/collapse_to_2000K.prim.00625.athdf"
  "$base/collapse_to_2000K.prim.00647.athdf"
)
sha256sum collapse_gravity_audit_hdf5 "${hdfs[@]}" > middle_gravity_hashes.txt
scontrol show job "$SLURM_JOB_ID" > middle_gravity_job.txt
./collapse_gravity_audit_hdf5 "${hdfs[@]}" > middle_gravity_audit.csv
