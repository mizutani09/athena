#!/bin/bash
# Diagnostic-only CPU sampling profile of the fixed Mach 2/5 FLD source.
# Required: WOR227_BASE_ROOT, WOR227_PROFILE_ROOT, WOR227_SOURCE_COMMIT,
# WOR227_SRC_TREE, WOR227_RUNNER_COMMIT.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor227_fld_profile
set -euo pipefail

base_root=${WOR227_BASE_ROOT:?}
profile_root=${WOR227_PROFILE_ROOT:?}
source_commit=${WOR227_SOURCE_COMMIT:?}
src_tree=${WOR227_SRC_TREE:?}
runner_commit=${WOR227_RUNNER_COMMIT:?}
job=$profile_root/jobs/$SLURM_JOB_ID
mkdir -p "$job/source" "$job/runs"
cp -a "$base_root/source/." "$job/source/"

source /etc/profile.d/modules.sh
export MODULEPATH=/opt/modulefiles:/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module use /opt/modulefiles /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles /work/opt/local/modulefiles >/dev/null 2>&1
module load intel/2024.0 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
module list > "$job/modules.txt" 2>&1
printf 'source_commit=%s\nsrc_tree=%s\nrunner_commit=%s\njob_id=%s\n' \
  "$source_commit" "$src_tree" "$runner_commit" "$SLURM_JOB_ID" > "$job/manifest.txt"
sha256sum "$profile_root/scripts/run_fld_gprof_xd.sbatch" > "$job/runner.sha256"

configure=(--prob=nrfld_radiative_shock --coord=cartesian --eos=adiabatic
  -nrmgfld -hdf5 -mpi --cxx=icpx --mpiccmd=mpiicpx '--cflag=-O3 -pg')
printf '%q ' "${configure[@]}" > "$job/configure.args"
cd "$job/source"
python3 configure.py "${configure[@]}" > "$job/configure.log" 2>&1
make -j8 > "$job/build.log" 2>&1
sha256sum bin/athena > "$job/binary.sha256"

cat > "$job/rank_wrapper.sh" <<'EOF'
#!/bin/bash
set -euo pipefail
rank=${SLURM_PROCID:?}
run_dir=${WOR227_RUNDIR:?}/rank$rank
mkdir -p "$run_dir"
cd "$run_dir"
exec "$@"
EOF
chmod +x "$job/rank_wrapper.sh"
sha256sum "$job/rank_wrapper.sh" > "$job/wrapper.sha256"

for mach in 2 5; do
  run_dir=$job/runs/mach$mach
  mkdir -p "$run_dir"
  input=$base_root/source/inputs/radiation/athinput.nrfld_radiative_shock_mach$mach
  cp "$input" "$run_dir/input.template"
  sha256sum "$input" > "$run_dir/input.sha256"
  if [[ $mach == 2 ]]; then cycles=12; else cycles=6; fi
  args=("time/nlim=$cycles" time/tlim=1e60
    output2/dt=1e60 output3/dt=1e60 output4/dt=1e60)
  printf '%q ' "${args[@]}" > "$run_dir/runtime.args"
  export WOR227_RUNDIR=$run_dir
  srun --mpi=pmi2 --cpu-bind=cores -N1 -n8 --ntasks-per-node=8 \
    "$job/rank_wrapper.sh" "$job/source/bin/athena" -i "$run_dir/input.template" \
    "${args[@]}" > "$run_dir/stdout.log" 2> "$run_dir/stderr.log"
  grep -q 'Terminating on cycle limit' "$run_dir/stdout.log"
  for rank in {0..7}; do
    test -s "$run_dir/rank$rank/gmon.out"
    gprof -b "$job/source/bin/athena" "$run_dir/rank$rank/gmon.out" \
      > "$run_dir/rank$rank/gprof.txt"
  done
done
printf 'PASS\n' > "$job/complete"
