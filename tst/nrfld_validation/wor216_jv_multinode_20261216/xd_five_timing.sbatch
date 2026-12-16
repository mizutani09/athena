#!/usr/bin/env bash
# Run as sbatch --export=ALL,CASE_NAME=wide|sharp xd_five_timing.sbatch
#SBATCH --job-name=w216_jv_5node
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=560
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=2
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/timing_%j.log
set -euo pipefail
: "${CASE_NAME:?choose wide or sharp}"
if [[ "$CASE_NAME" != wide && "$CASE_NAME" != sharp ]]; then exit 2; fi
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :
root=/work/mizutaniks/wor216_multinode_20261216
bins=/work/mizutaniks/wor216_default_jv_20261216
outroot=$root/timing_$CASE_NAME
mkdir -p "$outroot"
scontrol show job "$SLURM_JOB_ID" > "$outroot/slurm_job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$outroot/slurm_nodes.txt"
sha256sum "$root/inputs/five_${CASE_NAME}_60.in" \
  "$bins/base_source/bin/athena" "$bins/jv_source/bin/athena" \
  "$bins/gate_source/bin/athena" > "$outroot/hashes.txt"
for rep in 1 2 3; do
  if [[ $rep == 1 ]]; then order='base jv gate';
  elif [[ $rep == 2 ]]; then order='gate jv base';
  else order='jv base gate'; fi
  for mode in $order; do
    out=$outroot/${mode}_${rep}
    mkdir -p "$out"
    cp "$root/inputs/five_${CASE_NAME}_60.in" "$out/input.used"
    env | grep -E '^(ATHENA_|OMP_|I_MPI_PIN)' | sort > "$out/environment.txt"
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 560 \
        "$bins/${mode}_source/bin/athena" -i "$out/input.used" -d "$out" \
        > "$out/run.log" 2>&1
    if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
       ! grep -q 'cycle=60' "$out/mpi-0.log" || \
       [[ $(grep -c '\[NR\] status=converged' "$out/mpi-0.log") -lt 60 ]] || \
       [[ $(find "$out" -maxdepth 1 -name 'performance_rank*.json' | wc -l) -ne 560 ]]; then
      exit 1
    fi
    echo returncode=0 > "$out/status.txt"
  done
done
