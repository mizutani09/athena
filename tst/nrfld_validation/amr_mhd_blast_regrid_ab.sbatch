#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=amr_mhd_blast_ab
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor231_amr_blast_regrid_20261215/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor231_amr_blast_regrid_20261215
src=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/amr_blast_regrid_source
mkdir -p "$root"
rm -f "$root/status.txt"
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_AMR_BLAST_DELAY_REFINE=1
export ATHENA_AMR_MHD_REMAP_TRACE=1
cd "$src"
if [[ "${ATHENA_SKIP_AMR_BLAST_CONFIGURE:-0}" != 1 ]]; then
  python3 ./configure.py --prob=blast -b -mpi -hdf5 --cxx=icpx \
    --mpiccmd=mpiicpx \
    --hdf5_path=/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0 \
    > "$root/configure.log" 2>&1
fi
make -j16 > "$root/build.log" 2>&1
sha256sum bin/athena "$root/athinput.amr_mhd_blast_regrid" \
  src/mesh/mesh_refinement.cpp "$0" > "$root/provenance.sha256"
cd "$root"
for arm in ${ATHENA_AMR_BLAST_ARMS:-baseline thermal conserve}; do
  unset ATHENA_AMR_MHD_THERMAL_REMAP ATHENA_AMR_MHD_CONSERVE ATHENA_AMR_MHD_MIN_T
  if [[ "$arm" != baseline ]]; then export ATHENA_AMR_MHD_THERMAL_REMAP=1; fi
  if [[ "$arm" == conserve ]]; then export ATHENA_AMR_MHD_CONSERVE=1; fi
  mkdir -p "$root/$arm"
  if "$src/bin/athena" -i "$root/athinput.amr_mhd_blast_regrid" \
      -d "$root/$arm" job/problem_id="blast_$arm" > "$root/$arm/run.log" 2>&1 \
      && grep -q 'Number of MeshBlocks = ' "$root/$arm/run.log"; then
    echo PASS > "$root/$arm/status.txt"
  else
    echo FAIL > "$root/$arm/status.txt"
  fi
done
echo COMPLETE > "$root/status.txt"
