#!/usr/bin/env bash
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=23:30:00
#SBATCH --job-name=wor214_obl3d_ext
#SBATCH --output=/work/mizutaniks/wor214_oblique3d_20261221/extended_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2021.11 compiler-rt/2024.0.2 oclfpga/2024.0.0
module load compiler/2024.0.2 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor214_oblique3d_20261221
binary=$root/source/bin/athena
pgen=$root/source/src/pgen/nrfld_narechania_oblique3d.cpp
printf '%s  %s\n' 4e2c4e844ac463d3ca813aa6312b46549b5e32c73e1ea43449ebead393d4d539 "$binary" | sha256sum -c -
printf '%s  %s\n' db55cf363bde6a330bea97d7d57b0196c984bfc55fa2700795c56ca801935b70 "$pgen" | sha256sum -c -
: "${RUN_LIST:?Set RUN_LIST to an absolute file with one run directory per line}"
mapfile -t run_dirs < "$RUN_LIST"
failed=0
for run in "${run_dirs[@]}"; do
  [[ -z "$run" || "$run" == \#* ]] && continue
  cd "$run"
  if [[ -s complete.txt ]]; then
    echo "Already completed: $run"
    continue
  fi
  echo "START $(date -Ins) $run"
  cp "$0" job_script.sbatch
  module list 2>modules.log
  scontrol show job "$SLURM_JOB_ID" >slurm_job.txt
  sha256sum "$binary" "$pgen" input setup.json >manifest.sha256
  date -Ins >start.txt
  if /usr/bin/time -v -o resources.txt mpirun -np "$SLURM_NTASKS" "$binary" -i input </dev/null >run.log 2>run.err &&
     grep -q 'Terminating on time limit' run.log &&
     test -s narechania_oblique3d.hst; then
    last_hdf=$(find . -maxdepth 1 -name 'narechania_oblique3d.prim.*.athdf' | sort | tail -1)
    if [[ -n "$last_hdf" ]]; then
      sha256sum narechania_oblique3d.prim.00000.athdf >initial_hdf.sha256
      sha256sum "$last_hdf" >final_hdf.sha256
    fi
    date -Ins >complete.txt
    echo "COMPLETE $(date -Ins) $run"
  else
    echo "FAILED $(date -Ins) $run"
    date -Ins >failed.txt
    failed=$((failed+1))
  fi
done
exit "$failed"
