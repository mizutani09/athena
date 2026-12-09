#!/usr/bin/env bash
# Fixed five-level pure-diffusion SMR mesh, three processes per allocation.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=5
#SBATCH --ntasks=560
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:20:00
#SBATCH --job-name=wor223_smr5diff_n5
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor223_smr5diff_n5_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
base=/work/mizutaniks/wor221_226_20261209/output/wor221_amr_job359805
root=/work/mizutaniks/wor221_226_20261209
nodes=5
ranks=$((112*nodes))
test "$SLURM_NTASKS" -eq "$ranks"
run=$root/output/wor223_smr5_diff_strong_n${nodes}_job${SLURM_JOB_ID}
mkdir "$run"
cp "$0" "$run/job_script.sbatch"
cp "$root/inputs/wor223_smr5_diffusion_pilot.input" "$run/input.used"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
sha256sum "$run/input.used" "$base/build_source/bin/athena" "$base/pgen.sha256" \
  > "$run/input_binary_source.sha256"
printf 'base_commit=54494e9ee31c8abf87e2a7b9429748516383dd5d\nbase_src_tree=62db17d416cd7f2e733b134d95f939a7c33746cf\nverification_pgen=wor221_nrfld_diff_amr_interface.cpp\n' \
  > "$run/fixed_source_assertion.txt"
srun --mpi=pmi2 -N "$nodes" -n "$ranks" --ntasks-per-node=112 hostname \
  | sort | uniq -c > "$run/placement.txt"
test "$(wc -l < "$run/placement.txt")" -eq "$nodes"
cd "$run"
srun --mpi=pmi2 --cpu-bind=cores -N "$nodes" -n "$ranks" \
  --ntasks-per-node=112 "$base/build_source/bin/athena" -i input.used -m "$ranks" \
  > mesh_structure_stdout.log 2> mesh_structure_stderr.log
grep -q 'Number of physical refinement levels = 5' mesh_structure_stdout.log
for rep in 1 2 3; do
  repdir=$run/repeat${rep}
  mkdir "$repdir"
  cat > "$repdir/rank_wrapper.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
  chmod +x "$repdir/rank_wrapper.sh"
  cd "$repdir"
  date -Ins > start.txt
  srun --mpi=pmi2 --cpu-bind=cores -N "$nodes" -n "$ranks" \
    --ntasks-per-node=112 "$repdir/rank_wrapper.sh" \
    "$base/build_source/bin/athena" -i "$run/input.used" \
    time/nlim=11 performance/enabled=true performance/warmup=1 \
    output1/dcycle=1000000 output2/dcycle=-1 \
    > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
  test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq "$ranks"
  date -Ins > complete.txt
done
date -Ins > "$run/complete.txt"
