#!/usr/bin/env bash
# Reuses the SHA-verified, pinned NR-FLD binary built for WOR-214 on XD.
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor214_rk2
#SBATCH --output=/work/mizutaniks/wor214_wave_rk2_20261217/slurm_%A_%a.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2021.11 compiler-rt/2024.0.2 oclfpga/2024.0.0
module load compiler/2024.0.2 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm

root=/work/mizutaniks/wor214_wave_rk2_20261217
source_dir=/work/mizutaniks/wor214_wave_hires_20261212/source
binary=$source_dir/bin/athena
pgen=$source_dir/src/pgen/nrfld_narechania_wave.cpp
printf '%s  %s\n' \
  406d35c718a952a4300e3d5f38a24645a9bb59947397e45cbea1169310e45ea0 "$binary" \
  | sha256sum -c -
printf '%s  %s\n' \
  e58266e463b4a57705335504d12dbfb1197ab25d13bc93f4dccba118784c968c "$pgen" \
  | sha256sum -c -

if [[ -n ${RK2_PILOT_CASE:-} ]]; then
  case_name=$RK2_PILOT_CASE
else
  mapfile -t cases < "$root/array_cases.txt"
  case_name=${cases[$SLURM_ARRAY_TASK_ID]}
fi
run=$root/runs/$case_name
cd "$run"
grep -qx 'integrator = rk2' input
cp "$root/run_rk2.sbatch" job_script.sbatch
module list 2> modules.log
scontrol show job "$SLURM_JOB_ID" > slurm_job.txt
sha256sum "$binary" > binary.sha256
sha256sum "$pgen" > pgen.sha256
sha256sum input setup.json > input_setup.sha256
date -Ins > start.txt
/usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" -i input \
  > run.log 2> run.err
grep -q 'Terminating on time limit' run.log
test -s narechania_wave.prim.00000.athdf
sha256sum narechania_wave.prim.00000.athdf > initial_hdf.sha256
last_hdf=$(find . -maxdepth 1 -name 'narechania_wave.prim.*.athdf' | sort | tail -1)
sha256sum "$last_hdf" > final_hdf.sha256
date -Ins > complete.txt
