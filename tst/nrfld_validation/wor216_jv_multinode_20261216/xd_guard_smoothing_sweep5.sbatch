#!/usr/bin/env bash
# Screen post_schur_smooth 1,2,4,8 under the same five-node placement.
# The existing post=0 and post=16 studies remain separate cohorts.
#SBATCH --job-name=w216_gsmooth5
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=560
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=2
#SBATCH --mem=110G
#SBATCH --time=00:20:00
#SBATCH --output=/work/mizutaniks/wor216_multinode_20261216/guard_smooth5_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm I_MPI_PIN=1 I_MPI_PIN_DOMAIN=core
export OMP_NUM_THREADS=1 ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
root=/work/mizutaniks/wor216_multinode_20261216
bin=$root/guardface_source/bin/athena
outroot=$root/guard_smooth_sweep5
mkdir -p "$outroot"
scontrol show job "$SLURM_JOB_ID" > "$outroot/slurm_job.txt"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$outroot/slurm_nodes.txt"
sha256sum "$bin" > "$outroot/binary.sha256"
for case_name in wide sharp; do
  template=$root/inputs/five_${case_name}_60_default.in
  for sweeps in 1 2 4 8; do
    out=$outroot/${case_name}_post$sweeps
    mkdir -p "$out"
    sed "/^fgmres_threshold = /a post_schur_smooth = $sweeps" \
      "$template" > "$out/input.used"
    sha256sum "$out/input.used" > "$out/input.sha256"
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$out/time.txt" \
      mpirun -outfile-pattern "$out/mpi-%r.log" -np 560 \
        "$bin" -i "$out/input.used" -d "$out" > "$out/run.log" 2>&1
    if grep -q 'FATAL ERROR' "$out"/mpi-*.log || \
       ! grep -q 'cycle=60' "$out/mpi-0.log" || \
       [[ $(grep -c '\[NR\] status=converged' "$out/mpi-0.log") -lt 60 ]] || \
       [[ $(find "$out" -maxdepth 1 -name 'performance_rank*.json' | wc -l) -ne 560 ]]; then
      exit 1
    fi
    echo returncode=0 > "$out/status.txt"
  done
done
