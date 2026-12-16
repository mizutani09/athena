#!/usr/bin/env bash
#SBATCH --job-name=w216_gface3_224
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=2
#SBATCH --mem=110G
#SBATCH --time=00:20:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/guardface3_timing_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export OMP_NUM_THREADS=1 ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_multinode_20261216
old=/work/mizutaniks/wor216_guard_jv_derivative_20261215
orig="$root/guardface2_source/bin/athena"
face="$root/guardface3_source/bin/athena"
outroot="$root/guardface3_timing"
mkdir -p "$outroot"
scontrol show job "$SLURM_JOB_ID" > "$outroot/slurm_job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$outroot/slurm_nodes.txt"
sha256sum "$orig" "$face" > "$outroot/binaries.sha256"
for case_name in wide sharp; do
  if [[ "$case_name" == wide ]]; then
    input=/work/mizutaniks/wor216_default_jv_20261216/inputs/speed60_perf.in
  else input=/work/mizutaniks/wor216_default_jv_20261216/inputs/sharp_speed60_perf.in; fi
  for rep in 1 2 3; do
    if (( rep % 2 )); then order='orig face'; else order='face orig'; fi
    for mode in $order; do
      out="$outroot/${case_name}_${mode}_${rep}"
      mkdir -p "$out"
      cp "$input" "$out/input.used"
      if [[ "$mode" == orig ]]; then bin="$orig"; else bin="$face"; fi
      /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
        mpirun -outfile-pattern "$out/mpi-%r.log" -np 224 \
          "$bin" -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
      if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
         ! grep -q 'cycle=60' "$out/mpi-0.log" || \
         [[ $(grep -c '\[NR\] status=converged' "$out/mpi-0.log") -lt 60 ]] || \
         [[ $(find "$out" -maxdepth 1 -name 'performance_rank*.json' | wc -l) -ne 224 ]]; then
        exit 1
      fi
      echo returncode=0 > "$out/status.txt"
    done
  done
done
