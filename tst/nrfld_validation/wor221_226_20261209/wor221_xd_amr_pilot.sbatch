#!/usr/bin/env bash
# Fixed AMR cosine diffusion: same one-step initial state, three solver selections.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor221_amr_pilot
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor221_amr_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor221_226_20261209
source_root=/work/mizutaniks/wor218_n8192_20261209/source
run=$root/output/wor221_amr_job${SLURM_JOB_ID}
mkdir "$run" "$run/build_source"
cp -a "$source_root/configure.py" "$source_root/Makefile.in" "$source_root/src" "$run/build_source/"
cp "$root/inputs/wor221_nrfld_diff_amr_interface.cpp" \
  "$run/build_source/src/pgen/nrfld_diff_amr_interface.cpp"
cp "$0" "$run/job_script.sbatch"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
sha256sum "$run/build_source/src/pgen/nrfld_diff_amr_interface.cpp" > "$run/pgen.sha256"
cd "$run/build_source"
/home/mizutaniks/.conda/envs/py311env/bin/python configure.py \
  --prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -h5double -mpi --cflag=-O3 \
  > "$run/configure.log" 2>&1
make -j8 > "$run/build.log" 2>&1
binary=$run/build_source/bin/athena
sha256sum "$binary" > "$run/binary.sha256"
for label in fgmres_none fgmres_mg mg; do
  case_dir=$run/$label
  mkdir "$case_dir" "$case_dir/output"
  cp "$root/inputs/wor221_amr_n64_base.input" "$case_dir/input.used"
  sed -i -e 's/^nlim       = 1000$/nlim       = 1/' \
    -e 's/^tlim       = 0.003$/tlim       = 0.0006/' \
    -e "s/^problem_id = n64_amr$/problem_id = wor221_${label}/" "$case_dir/input.used"
  if [ "$label" = fgmres_none ]; then
    sed -i '/^linear_solver = fgmres$/a linear_preconditioner = none' "$case_dir/input.used"
    opts=(nrfld/linear_solver=fgmres)
  elif [ "$label" = fgmres_mg ]; then
    sed -i '/^linear_solver = fgmres$/a linear_preconditioner = mg_vcycle' "$case_dir/input.used"
    opts=(nrfld/linear_solver=fgmres)
  else
    opts=(nrfld/linear_solver=mg)
  fi
  sha256sum "$case_dir/input.used" > "$case_dir/input.sha256"
  printf '%s\n' "${opts[@]}" > "$case_dir/cli_options.txt"
  cd "$case_dir"
  /usr/bin/time -v -o resources.txt mpirun -np 8 "$binary" \
    -i input.used -d output "${opts[@]}" > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  test -s output/wor221_${label}.fields.00001.athdf
  date -Ins > complete.txt
done
date -Ins > "$run/complete.txt"
