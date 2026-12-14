#!/bin/bash -l
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=amr_mhd_blast_2rank
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor231_amr_blast_regrid_20261215/two_rank/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor231_amr_blast_regrid_20261215
src=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/amr_blast_regrid_source
mkdir -p "$root/two_rank"
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_AMR_BLAST_DELAY_REFINE=1
export ATHENA_AMR_MHD_REMAP_TRACE=1
for arm in baseline conserve; do
  unset ATHENA_AMR_MHD_THERMAL_REMAP ATHENA_AMR_MHD_CONSERVE
  if [[ "$arm" == conserve ]]; then
    export ATHENA_AMR_MHD_THERMAL_REMAP=1
    export ATHENA_AMR_MHD_CONSERVE=1
  fi
  dir="$root/two_rank/$arm"
  mkdir -p "$dir"
  mpirun -np 2 "$src/bin/athena" -i "$root/athinput.amr_mhd_blast_regrid" \
    -d "$dir" job/problem_id="blast_2rank_$arm" > "$dir/run.log" 2>&1
  grep -q 'Number of MeshBlocks = 64;' "$dir/run.log"
  echo PASS > "$dir/status.txt"
done
sha256sum "$src/bin/athena" "$root/athinput.amr_mhd_blast_regrid" "$0" \
  > "$root/two_rank/provenance.sha256"
