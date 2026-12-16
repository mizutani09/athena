#!/bin/bash -l
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=320
#SBATCH --ntasks-per-node=64
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --job-name=w231_c19885_ab
#SBATCH --output=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/opacity_gate/wor231_c19885_gate_20261216/slurm-%j.out
set -euo pipefail
root=/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210
base="$root/opacity_gate/wor231_conservative_long_20261215"
gate="$root/opacity_gate/wor231_c19885_gate_20261216"
binary="$base/athena_conservative"
restart="$base/segments/w231_0017/output/w231_0017.final.rst"
reader=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/scripts/read_restart.py
mkdir -p "$gate"
[[ $(sha256sum "$binary" | cut -d' ' -f1) == f3e2d046c7ec91949f681749a1a68e3379845122977cc383a5874f368a1feeed ]]
[[ $(sha256sum "$restart" | cut -d' ' -f1) == cc3b8c68cf36392f93fe3dc46aac7c88f4bde1ac3190be442e22f9dab5e15ad3 ]]
[[ $(python3 "$reader" "$restart" --field cycle) == 19885 ]]
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export I_MPI_FABRICS=shm:ofi OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=1
export ATHENA_AMR_MHD_CONSERVE=1
export ATHENA_AMR_MHD_MIN_T=13.0
export ATHENA_AMR_MHD_REMAP_TRACE=1
unset ATHENA_AMR_MHD_THERMAL_REMAP
{
  date -Is
  sha256sum "$binary" "$restart" "$0"
  scontrol show job "$SLURM_JOB_ID"
} > "$gate/provenance_${SLURM_JOB_ID}.txt"
for arm in level14_default level15_two_point; do
  case "$arm" in
    level14_default) level=14; unset ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION;;
    level15_two_point) level=15; export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=0;;
  esac
  out="$gate/$arm"
  mkdir -p "$out/output"
  cd "$root"
  set +e
  mpirun -np "$SLURM_NTASKS" "$binary" -r "$restart" -d "$out/output" \
    -t 00:08:00 job/problem_id="$arm" mesh/numlevel="$level" \
    time/cfl_number=0.3 time/tlim=10000 time/nlim=19886 \
    output1/dcycle=1 output2/dcycle=1000000 output4/dcycle=1000000 \
    nrfld/diagnostic_verbosity=0 nrfld/jacobian_check=false \
    nrfld/jacobian_check_each_cycle=false > "$out/run.log" 2>&1
  code=$?
  set -e
  actual=none
  if [[ -s "$out/output/$arm.final.rst" ]]; then
    actual=$(python3 "$reader" "$out/output/$arm.final.rst" --field cycle)
  fi
  printf '%s exit=%s cycle=%s level=%s tangential=%s\n' "$arm" "$code" "$actual" "$level" \
    "${ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION-unset}" | tee -a "$gate/status_${SLURM_JOB_ID}.txt"
done
