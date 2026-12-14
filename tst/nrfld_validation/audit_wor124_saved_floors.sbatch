#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --job-name=wor124_floor_audit
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor231_saved_floor_audit_20261215/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor231_saved_floor_audit_20261215
cd "$root"
source /etc/profile.d/modules.sh
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
mpiicpx -O2 -std=c++11 \
  -I/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/include \
  audit_wor124_saved_floors_hdf5.cpp \
  -L/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/lib \
  -Wl,-rpath,/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/lib \
  -lhdf5 -o audit_saved_floors
awk -F, 'FNR>1 {print $NF}' longchain.csv early.csv late.csv | sort -u > paths.txt
mapfile -t files < paths.txt
./audit_saved_floors "${files[@]}" > saved_floor_audit.csv
sha256sum audit_wor124_saved_floors_hdf5.cpp audit_saved_floors \
  longchain.csv early.csv late.csv paths.txt saved_floor_audit.csv > provenance.sha256
