#!/usr/bin/env bash
# sbatch --export=ALL,CASE_NAME=wide|sharp,STEPS=1|60
#SBATCH --job-name=w216_default5
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=560
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=2
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/default5_%j.log
set -euo pipefail
: "${CASE_NAME:?}"
: "${STEPS:?}"
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export OMP_NUM_THREADS=1 ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
root=/work/mizutaniks/wor216_multinode_20261216
bins=/work/mizutaniks/wor216_default_jv_20261216
if [[ "$STEPS" == 1 ]]; then suffix=pilot; repeats=1;
else suffix=60; repeats=3; fi
input="$root/inputs/five_${CASE_NAME}_${suffix}_default.in"
outroot="$root/default5_${CASE_NAME}_${STEPS}"
mkdir -p "$outroot"
scontrol show job "$SLURM_JOB_ID" > "$outroot/slurm_job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$outroot/slurm_nodes.txt"
sha256sum "$input" "$bins/base_source/bin/athena" \
  "$bins/gate_source/bin/athena" "$root/stateface_source/bin/athena" \
  > "$outroot/hashes.txt"
for rep in $(seq 1 "$repeats"); do
  if [[ $rep == 1 ]]; then order='base gate face';
  elif [[ $rep == 2 ]]; then order='face gate base';
  else order='gate base face'; fi
  for mode in $order; do
    out="$outroot/${mode}_${rep}"
    mkdir -p "$out"
    cp "$input" "$out/input.used"
    if [[ "$mode" == face ]]; then bin="$root/stateface_source/bin/athena";
    else bin="$bins/${mode}_source/bin/athena"; fi
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 560 \
        "$bin" -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
    if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
       ! grep -q "cycle=$STEPS" "$out/mpi-0.log" || \
       [[ $(grep -c '\[NR\] status=converged' "$out/mpi-0.log") -lt "$STEPS" ]]; then
      exit 1
    fi
    if [[ "$STEPS" == 60 ]] && \
       [[ $(find "$out" -maxdepth 1 -name 'performance_rank*.json' | wc -l) -ne 560 ]]; then
      exit 1
    fi
    echo returncode=0 > "$out/status.txt"
  done
done
