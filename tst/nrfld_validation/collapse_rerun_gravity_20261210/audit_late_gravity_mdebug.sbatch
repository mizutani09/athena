#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --job-name=collapse_grav_audit
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/late-audit-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
collapse=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116
hdfs=(
  "$collapse/secondcollapse_2000K_20261204/long_chain/output/collapse_to_2000K.prim.00760.athdf"
  "$collapse/secondcollapse_2000K_20261204/eos_edge_chain/output/collapse_to_eos_edge.prim.00763.athdf"
  "$collapse/secondcollapse_2000K_20261204/eos_edge_nrghost_chain/output/collapse_to_eos_edge.prim.00765.athdf"
  "$collapse/secondcore_table_gate_20261207/refine_job_358498_stage_3/output/refine_10cycle.prim.00869.athdf"
)
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
cd "$root"
mpiicpx -O2 -std=c++11 \
  -I/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/include \
  collapse_gravity_audit_hdf5.cpp \
  -L/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/lib \
  -Wl,-rpath,/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/lib \
  -lhdf5 -o collapse_gravity_audit_hdf5
sha256sum collapse_gravity_audit_hdf5.cpp collapse_gravity_audit_hdf5 "${hdfs[@]}" \
  > late_gravity_hashes.txt
scontrol show job "$SLURM_JOB_ID" > late_gravity_job.txt
./collapse_gravity_audit_hdf5 "${hdfs[@]}" > late_gravity_audit.csv
