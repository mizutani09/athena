#!/usr/bin/env bash
# Fixed-source Mach-5, base 4096 + one AMR level (N8192 finest) pilot.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor218_pilot
#SBATCH --output=/work/mizutaniks/wor218_n8192_20261209/jobs/pilot_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor218_n8192_20261209
repo=$root/source
output=$root/output
python=/home/mizutaniks/.conda/envs/py311env/bin/python
test "$(sha256sum "$root/wor218_fixed_repository_54494e9e.tar.gz" | cut -d' ' -f1)" = \
  f15df0813865f94907324160c92d28d7575e4bb6d64354b4fbe08400ed4cdb15
test "$SLURM_NTASKS" -eq 128
module list 2> "$root/jobs/pilot_modules.log"
scontrol show job "$SLURM_JOB_ID" > "$root/jobs/pilot_slurm_job.txt"
mkdir -p "$output"
cd "$repo"
"$python" tst/nrfld_validation/radiative_shock_validation.py \
  --output-root "$output" --run-name fixed_n8192_pilot100 \
  --case mach5 --preset hpc --layout amr --nx1-mach5 4096 \
  --slab 4 --mpi-ranks 128 --nlim 100 --run-timeout 1200 \
  > "$root/jobs/pilot_runner.log" 2>&1
"$python" - "$output/fixed_n8192_pilot100/summary.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d["status"]=="exploratory_cycle_limit",d
x=d["cases"]["mach5"]["execution"]
assert x["cycles"]==100 and x["solver"]["good"] and 1 in x["mesh_levels_final"],x
print("PILOT_OK",x["time"],x["wall_seconds"],x["meshblocks_final"])
PY
date -Ins > "$root/jobs/pilot_complete.txt"
