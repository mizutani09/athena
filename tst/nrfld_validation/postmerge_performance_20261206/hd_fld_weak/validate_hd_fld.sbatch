#!/bin/bash
# Output-enabled numerical check outside the performance timing window.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --job-name=postmerge_hd_fld_validate
#SBATCH --output=/work/mizutaniks/fld_postmerge_perf_20261206/hd_fld_weak_20261206/validate_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
base=/work/mizutaniks/fld_postmerge_perf_20261206
root=$base/hd_fld_weak_20261206
run=$root/validate_${SLURM_JOB_ID}
mkdir -p "$run"
cd "$run"
scontrol show job "$SLURM_JOB_ID" > slurm_job.txt
module list 2> modules.log
sha256sum "$base/athinput.weak64" "$root/bin/hd_fld" > sha256.txt
sed 's/dcycle = 1000000/dcycle = 4/' "$base/athinput.weak64" > input.txt
cat >> input.txt <<'EOF'
<output3>
file_type = hdf5
id = uov
variable = uov
dcycle = 4
EOF
sha256sum input.txt >> sha256.txt
srun --mpi=pmi2 --cpu-bind=cores -n 1 "$root/bin/hd_fld" \
  -i input.txt time/nlim=4 \
  mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
mkdir -p no_hdf5
cd no_hdf5
srun --mpi=pmi2 --cpu-bind=cores -n 1 "$root/bin/hd_fld" \
  -i "$base/athinput.weak64" time/nlim=4 \
  mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
  output2/dcycle=-1 > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
test ! -e final_weak64.prim.00000.athdf
date -Ins > "$run/complete.txt"
