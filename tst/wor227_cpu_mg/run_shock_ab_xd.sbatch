#!/bin/bash
# Mach 2/5 NR-FLD short A/B. Baseline and trial binaries are built separately.
# Required: WOR227_BASE_ROOT, WOR227_SHOCK_ROOT, WOR227_BASE_BUILD,
# WOR227_TRIAL_BUILD, WOR227_MACH=2|5, WOR227_NLIM.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_shock_ab
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
shock_root=${WOR227_SHOCK_ROOT:?}
base_build=${WOR227_BASE_BUILD:?}
trial_build=${WOR227_TRIAL_BUILD:?}
mach=${WOR227_MACH:?}
nlim=${WOR227_NLIM:?}
[[ $mach == 2 || $mach == 5 ]]
[[ $nlim =~ ^[0-9]+$ && $nlim -ge 3 ]]
job=$shock_root/runs/mach${mach}_${nlim}_${SLURM_JOB_ID}
mkdir -p "$job/runs"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
env | grep -E '^(ATHENA_|I_MPI_|OMP_)' | sort > "$job/environment.txt"
printf 'mach=%s\nnlim=%s\nbase_build=%s\ntrial_build=%s\njob_id=%s\n' \
  "$mach" "$nlim" "$base_build" "$trial_build" "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$shock_root/scripts/run_shock_ab_xd.sbatch" > "$job/runner.sha256"

base_bin=$shock_root/builds/base_${base_build}/build/bin/athena
trial_bin=$shock_root/builds/trial_${trial_build}/build/bin/athena
source_input=$base_root/source/inputs/radiation/athinput.nrfld_radiative_shock_mach${mach}
test -x "$base_bin" && test -x "$trial_bin" && test -f "$source_input"
sha256sum "$base_bin" "$trial_bin" "$source_input" > "$job/sources.sha256"
cp "$source_input" "$job/input.template"
sed -i "/^<output2>/a dcycle = $nlim" "$job/input.template"
sed -i "/^<output3>/a dcycle = $nlim" "$job/input.template"
printf '\n<performance>\nenabled = true\nwarmup = 2\n' >> "$job/input.template"
sha256sum "$job/input.template" > "$job/effective_input.sha256"
args=(time/nlim="$nlim" time/tlim=1e60
  output2/dt=-1 output2/dcycle="$nlim"
  output3/dt=-1 output3/dcycle="$nlim" output4/dt=1e60)
printf '%q ' "${args[@]}" > "$job/runtime.args"

for label in A1 B1 B2 A2; do
  run_dir=$job/runs/$label
  mkdir -p "$run_dir"
  cp "$job/input.template" "$run_dir/input.template"
  if [[ $label == A* ]]; then binary=$base_bin; else binary=$trial_bin; fi
  cd "$run_dir"
  printf '%s before %s\n' "$(date -u +%FT%TZ)" "$label" >> "$job/node_jobs.txt"
  squeue -h -w "$SLURMD_NODENAME" -o '%i %u %T %C' >> "$job/node_jobs.txt"
  srun --mpi=pmi2 --cpu-bind=cores -N1 -n8 --ntasks-per-node=8 \
    "$binary" -i input.template "${args[@]}" > stdout.log 2> stderr.log
  printf '%s after %s\n' "$(date -u +%FT%TZ)" "$label" >> "$job/node_jobs.txt"
  squeue -h -w "$SLURMD_NODENAME" -o '%i %u %T %C' >> "$job/node_jobs.txt"
  grep -q 'Terminating on cycle limit' stdout.log
  test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq 8
  test "$(find . -maxdepth 1 -name '*.final.rst' | wc -l)" -eq 1
  test "$(find . -maxdepth 1 -name '*.prim_x.00001.athdf' | wc -l)" -eq 1
  test "$(find . -maxdepth 1 -name '*.uov_x.00001.athdf' | wc -l)" -eq 1
  sha256sum ./*.hst ./performance_rank*.json > output.sha256
  find . -maxdepth 1 -type f -name '*.athdf' -print0 \
    | xargs -0 -r sha256sum >> output.sha256
  find . -maxdepth 1 -type f -name '*.final.rst' -print0 \
    | xargs -0 -r sha256sum >> output.sha256
done

cmp -s "$job/runs/A1/"*.hst "$job/runs/B1/"*.hst \
  && printf 'identical\n' > "$job/hst_compare.txt" \
  || printf 'different; inspect numerical tolerance\n' > "$job/hst_compare.txt"
printf 'PASS\n' > "$job/complete"
