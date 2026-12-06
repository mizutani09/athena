#!/bin/bash
# Final solver/source with only the old WOR-201 benchmark PGen added to build copies.
# The table-EOS source has a throwing error path inside an OpenMP SIMD region;
# use the old table benchmark's -qno-openmp-simd on both builds (O3/IPO/xhost stay on).
# Submit on M-debug; this does not touch the pinned source directory.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=postmerge_table_build
#SBATCH --output=/work/mizutaniks/fld_postmerge_perf_20261206/table_overlay_build_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1

root=/work/mizutaniks/fld_postmerge_perf_20261206
base=$root/table_overlay
seed=$base/nrfld_performance_table.cpp
input=$base/athinput.nrfld_performance_table_64
eos=/work/mizutaniks/wor183/paper64_build/source_nr/data/eos/protostellar_tomida2015_material.tab
opacity=/work/mizutaniks/wor183/paper64_build/source_nr/data/opacity/protostellar_semenov2003_nrm_c_a.h5
job=$base/build_pilot_${SLURM_JOB_ID}
mkdir -p "$job" "$base/bin"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
sha256sum "$seed" "$input" "$eos" "$opacity" "$root/src.sha256" > "$job/inputs.sha256"
date -Ins > "$job/start.txt"

for variant in mhd mhd_fld; do
  build=$job/build/$variant
  mkdir -p "$build"
  cp -a "$root/source/." "$build/"
  cp "$seed" "$build/src/pgen/nrfld_performance_table.cpp"
  diff -qr "$root/source/src" "$build/src" \
    --exclude=nrfld_performance_table.cpp > "$job/source_diff_${variant}.txt"
  test ! -s "$job/source_diff_${variant}.txt"
  cd "$build"
  common=(--prob=nrfld_performance_table --eos=general/eos_table
          --coord=cartesian -b -mpi -hdf5 -h5double
          --cxx=icpx --mpiccmd=mpiicpx --cflag=-qno-openmp-simd)
  if [[ "$variant" == mhd ]]; then
    python3 configure.py "${common[@]}" --flux=hlld > "$job/configure_mhd.log"
  else
    python3 configure.py "${common[@]}" --flux=hlld_fld -nrmgfld \
      > "$job/configure_mhd_fld.log"
  fi
  make clean > "$job/clean_${variant}.log"
  make -j16 > "$job/build_${variant}.log" 2>&1
  cp bin/athena "$base/bin/$variant"
  sha256sum "$base/bin/$variant" > "$base/bin/${variant}.sha256"
  srun --mpi=pmi2 -n 1 "$base/bin/$variant" -c \
    > "$base/bin/${variant}.config.txt"
done

for variant in mhd mhd_fld; do
  run=$job/$variant
  mkdir -p "$run"
  cd "$run"
  srun --mpi=pmi2 --cpu-bind=cores -n 1 /usr/bin/time \
    -f 'elapsed_s=%e maxrss_kb=%M' -o resources.txt \
    "$base/bin/$variant" -i "$input" \
    mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
    time/nlim=4 time/tlim=1.0e99 problem/dt=1.0e-5 \
    hydro/eos_file_name="$eos" fld/opacity_table_file="$opacity" \
    problem/opacity_mode=table performance/enabled=true performance/warmup=1 \
    output1/dcycle=1000000 output2/dcycle=1000000 \
    output3/dcycle=1000000 output3/variable=prim \
    > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
  test -f performance_rank0.json
done
date -Ins > "$job/complete.txt"
