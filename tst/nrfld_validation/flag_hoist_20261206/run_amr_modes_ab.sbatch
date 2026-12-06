#!/bin/bash
# Baseline/candidate numerical A/B for the optional centered-face and
# series-resistance modes on a static coarse/fine interface.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=flag_hoist_amr
#SBATCH --output=/work/mizutaniks/fld_flag_hoist_20261206/amr_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
root=/work/mizutaniks/fld_flag_hoist_20261206
fixed=/work/mizutaniks/fld_final_perf_20261206
job=$root/amr_${SLURM_JOB_ID}
mkdir -p "$job/runs"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
hostname > "$job/node.txt"
sha256sum "$root/source.patch" "$root/athinput.wor201_interface_amr_static_20261203" > "$job/inputs.sha256"
for variant in baseline candidate; do
  mkdir -p "$job/$variant"
  cp -a "$fixed/source/." "$job/$variant/"
  if [[ $variant == candidate ]]; then
    (cd "$job/$variant" && patch -p1 < "$root/source.patch") > "$job/patch.log"
  fi
  cd "$job/$variant"
  python3 configure.py --prob=nrfld_diff_amr_interface --eos=adiabatic \
    --coord=cartesian -nrmgfld -mpi -hdf5 -h5double \
    --cxx=icpx --mpiccmd=mpiicpx > "$job/${variant}_configure.log"
  make clean > "$job/${variant}_clean.log"
  make -j16 > "$job/${variant}_build.log" 2>&1
  sha256sum bin/athena > "$job/${variant}_binary.sha256"
  srun --mpi=pmi2 -n 1 bin/athena -c > "$job/${variant}_config.txt"
done
# The directory label "legacy" denotes no explicit environment overrides.
# On this multilevel Test-C problem, the source defaults to the conservative
# interface path: centered-face=false and series-resistance=true.
for mode in legacy centered_series; do
  if [[ $mode == centered_series ]]; then
    export ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE=1
    export ATHENA_NRFLD_CONSERVATIVE_SHARED_COEFF=1
    export ATHENA_WOR92_CENTERED_FACE_TRIAL=1
    export ATHENA_NRFLD_EXPERIMENTAL_SERIES_RESISTANCE=1
  else
    unset ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE ATHENA_NRFLD_CONSERVATIVE_SHARED_COEFF \
      ATHENA_WOR92_CENTERED_FACE_TRIAL ATHENA_NRFLD_EXPERIMENTAL_SERIES_RESISTANCE || true
  fi
  for variant in baseline candidate; do
    dir=$job/runs/${mode}_${variant}
    mkdir -p "$dir"
    cd "$dir"
    srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 2 \
      "$job/$variant/bin/athena" \
      -i "$root/athinput.wor201_interface_amr_static_20261203" \
      output2/dcycle=1 time/nlim=2 time/ncycle_out=1000000 \
      > stdout.log 2> stderr.log
    grep -q 'Terminating on cycle limit' stdout.log
    ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
  done
done
date -Ins > "$job/complete.txt"
