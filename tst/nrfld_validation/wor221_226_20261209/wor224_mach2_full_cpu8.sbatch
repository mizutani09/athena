#!/usr/bin/env bash
# Complete one physical-end Mach 2 case after the original 1-CPU allocation timeout.
#SBATCH --account=a
#SBATCH --partition=P-large-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=wor224_mach2_cpu8
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor224_mach2cpu8_%j.out
set -euo pipefail
: "${MACH2_LABEL:?use n256_plm,n256_ppm,n512_plm,n512_ppm}"
case "$MACH2_LABEL" in
  n256_plm|n256_ppm|n512_plm|n512_ppm) ;;
  *) exit 2 ;;
esac
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
original=$root/output/wor224_mach2_pilot_job359836
binary=$original/build_source/bin/athena
run=$root/output/wor224_mach2_${MACH2_LABEL}_cpu8_job${SLURM_JOB_ID}
mkdir -p "$run/$MACH2_LABEL/output"
cp "$0" "$run/job_script.sbatch"
cp "$original/binary.sha256" "$run/binary.sha256"
sha256sum -c "$run/binary.sha256"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
allocated_cpus=$(sed -n 's/.*AllocTRES=cpu=\([0-9][0-9]*\).*/\1/p' "$run/slurm_job.txt" | head -1)
if [[ -z "$allocated_cpus" || "$allocated_cpus" -lt 8 ]]; then
  echo "Expected at least 8 allocated CPUs, got ${allocated_cpus:-unknown}" >&2
  exit 3
fi
case_dir=$run/$MACH2_LABEL
cp "$root/inputs/wor224_mach2_full/wor224_mach2_${MACH2_LABEL}.input" "$case_dir/input.used"
sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
cd "$case_dir"
/usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
  -i input.used -d output > stdout.log 2> stderr.log
grep -q 'Terminating on time limit' stdout.log
! grep -Eq 'FATAL|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
test -s "output/wor224_mach2_${MACH2_LABEL}.prim_x.00001.athdf"
date -Ins > complete.txt
date -Ins > "$run/complete.txt"
