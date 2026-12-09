#!/usr/bin/env bash
# Two identical physical timesteps; first is an in-process timing warm-up.
# First-step solver logs remain available for iteration-sensitivity analysis.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor221_restart
#SBATCH --output=/work/mizutaniks/wor221_restart_20261210/jobs/restart_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
root=/work/mizutaniks/wor221_restart_20261210
source_root=/work/mizutaniks/wor218_n8192_20261209/source
case_name=${1:?uniform, amr, or varcoeff required}
case "$case_name" in uniform|amr|varcoeff) ;; *) exit 2;; esac
run=$root/output/restart_${case_name}_${SLURM_JOB_ID}
mkdir -p "$run/build_source" "$run/runs"
cp -a "$source_root/configure.py" "$source_root/Makefile.in" "$source_root/src" "$run/build_source/"
cp "$root/inputs/wor221_nrfld_diff_amr_interface.cpp" \
  "$run/build_source/src/pgen/nrfld_diff_amr_interface.cpp"
/home/mizutaniks/.conda/envs/py311env/bin/python \
  "$root/scripts/wor221_instrument_linear_clock.py" \
  "$run/build_source/src/linear_solver/schur_native_fgmres.cpp"
cp "$0" "$run/job_script.sbatch"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
sha256sum "$run/build_source/src/pgen/nrfld_diff_amr_interface.cpp" \
  "$run/build_source/src/linear_solver/schur_native_fgmres.cpp" > "$run/source_overlays.sha256"
cd "$run/build_source"
/home/mizutaniks/.conda/envs/py311env/bin/python configure.py \
  --prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -h5double -mpi --cflag=-O3 \
  > "$run/configure.log" 2>&1
make -j8 > "$run/build.log" 2>&1
binary=$run/build_source/bin/athena
sha256sum "$binary" > "$run/binary.sha256"
cat > "$run/rank_wrapper.sh" <<'SH'
#!/usr/bin/env bash
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$run/rank_wrapper.sh"
for pc in none mg_vcycle; do
    for width in 4 8 16 20 32 64; do
      for rep in 1 2 3 4 5; do
        dir=$run/runs/${case_name}_${pc}_r${width}_rep${rep}
        mkdir -p "$dir/output"
        cp "$root/inputs/perf_${case_name}.input" "$dir/input.used"
        cd "$dir"
        printf '%s\n' "nrfld/linear_preconditioner=$pc" \
          "nrfld/fgmres_restart=$width" > cli_options.txt
        sha256sum input.used > input.sha256
        date -Ins > start.txt
        set +e
        srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 8 "$run/rank_wrapper.sh" \
          "$binary" -i input.used -d output \
          "nrfld/linear_preconditioner=$pc" "nrfld/fgmres_restart=$width" \
          output1/dcycle=1000000 output2/dcycle=-1 \
          > stdout.log 2> stderr.log
        code=$?
        set -e
        echo "$code" > exit_code.txt
        date -Ins > end.txt
      done
    done
done
date -Ins > "$run/complete.txt"
