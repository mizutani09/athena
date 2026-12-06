#!/bin/bash
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=fld_postmerge_pilot
#SBATCH --output=/work/mizutaniks/fld_postmerge_perf_20261206/build_pilot_%j.out

set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
root=/work/mizutaniks/fld_postmerge_perf_20261206
source_dir=$root/source
input=$root/athinput.weak64
mkdir -p "$root/build" "$root/bin" "$root/pilot"
module list 2> "$root/modules.log"
date -Ins > "$root/build_start.txt"
hostname > "$root/build_host.txt"
lscpu > "$root/lscpu.txt"
sha256sum "$input" > "$root/input.sha256"

for variant in hd mhd mhd_fld; do
  build=$root/build/$variant
  mkdir -p "$build"
  cp -a "$source_dir/." "$build/"
  cd "$build"
  common=(--prob=nrfld_lis_performance_ideal --eos=adiabatic --coord=cartesian
          -mpi -hdf5 -h5double --cxx=icpx --mpiccmd=mpiicpx)
  if [[ "$variant" == hd ]]; then
    python3 configure.py "${common[@]}" --flux=hllc > "$root/configure_hd.log"
  elif [[ "$variant" == mhd ]]; then
    python3 configure.py "${common[@]}" -b --flux=hlld > "$root/configure_mhd.log"
  else
    python3 configure.py "${common[@]}" -b --flux=hlld_fld -nrmgfld > "$root/configure_mhd_fld.log"
  fi
  make clean > "$root/clean_${variant}.log"
  make -j16 > "$root/build_${variant}.log" 2>&1
  cp bin/athena "$root/bin/$variant"
  sha256sum "$root/bin/$variant" > "$root/bin/${variant}.sha256"
  srun --mpi=pmi2 -n 1 "$root/bin/$variant" -c > "$root/bin/${variant}.config.txt"
done

for variant in hd mhd mhd_fld; do
  run=$root/pilot/$variant
  mkdir -p "$run"
  cd "$run"
  srun --mpi=pmi2 --cpu-bind=cores -n 1 /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
    -o resources.txt "$root/bin/$variant" -i "$input" \
    time/nlim=4 mesh/nx1=64 mesh/nx2=64 mesh/nx3=64 \
    performance/warmup=1 > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  test -f performance_rank0.json
done
date -Ins > "$root/build_pilot_complete.txt"
