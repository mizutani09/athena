#!/usr/bin/env bash
# Submit with --export=ALL,CASE_NAME=wide|sharp,STEPS=1|60
#SBATCH --job-name=w216_ready5
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=560
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=2
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/guard_ready5_%j.log
set -euo pipefail
: "${CASE_NAME:?}"
: "${STEPS:?}"
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export OMP_NUM_THREADS=1
export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
root=/work/mizutaniks/wor216_multinode_20261216
bin=/work/mizutaniks/wor216_multinode_20261216/guard_ready_source/bin/athena
outroot="$root/guard_ready5_${CASE_NAME}_${STEPS}"
if [[ "$STEPS" == 1 ]]; then input="$root/inputs/five_${CASE_NAME}_pilot_default.in";
else input="$root/inputs/five_${CASE_NAME}_60_default.in"; fi
mkdir -p "$outroot"
scontrol show job "$SLURM_JOB_ID" > "$outroot/slurm_job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$outroot/slurm_nodes.txt"
sha256sum "$bin" "$input" > "$outroot/hashes.txt"
if [[ "$STEPS" == 1 ]]; then repeats=1; else repeats=3; fi
for rep in $(seq 1 "$repeats"); do
  if (( rep % 2 )); then order='off on'; else order='on off'; fi
  for mode in $order; do
    out="$outroot/${mode}_${rep}"
    mkdir -p "$out"
    cp "$input" "$out/input.used"
    if [[ "$mode" == on ]]; then export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1;
    else unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :; fi
    env | grep -E '^(ATHENA_|OMP_|I_MPI_PIN)' | sort > "$out/environment.txt"
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 560 \
      "$bin" -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
    expected=16; [[ "$mode" == on ]] && expected=0
    if ! grep -q "post_schur_smooth=$expected" "$out/mpi-0.log"; then exit 1; fi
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
