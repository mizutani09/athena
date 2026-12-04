#!/usr/bin/env bash
# Build without Lis on XD2000, then exercise the implicit native FGMRES/MG default.
#SBATCH --job-name=wor201_nolis
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=20G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor201-native-backend-20261203/nolis_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
export OMP_NUM_THREADS=1
ulimit -c 0
for var in CPATH LIBRARY_PATH LD_LIBRARY_PATH; do
  IFS=: read -r -a entries <<< "${!var:-}"
  filtered=()
  for entry in "${entries[@]}"; do
    case "$entry" in /work/opt/local/miniconda3/py312_24.9.2/*) ;; *) filtered+=("$entry");; esac
  done
  export "$var=$(IFS=:; printf '%s' "${filtered[*]}")"
done

root=/work/mizutaniks/wor201-native-backend-20261203
source_dir="$root/source"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$WOR201_SOURCE_SHA"
cd "$source_dir"
python3 configure.py --prob=nrfld_lis_performance_ideal --eos=adiabatic \
  -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx \
  '--cflag=-O3 -DMPICH_SKIP_MPICXX' > "$root/nolis-configure.log" 2>&1
make clean > "$root/nolis-clean.log" 2>&1
make -j8 > "$root/nolis-make.log" 2>&1
binary="$root/sample-athena-nolis"
cp bin/athena "$binary"

run="$root/runs/nolis_8rank_${SLURM_JOB_ID}"
mkdir -p "$run"
input="$run/athinput"
sed '/^linear_solver = fgmres$/d' \
  "$source_dir/inputs/radiation/athinput.nrfld_lis_performance_ideal_64" > "$input"
sha256sum "$binary" "$input" > "$run/manifest.sha256"
srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 8 --ntasks-per-node=8 \
  /usr/bin/time -f 'WOR201_TIME %e %M' "$binary" -i "$input" -d "$run" \
  mesh/nx1=32 mesh/nx2=32 mesh/nx3=32 \
  meshblock/nx1=16 meshblock/nx2=16 meshblock/nx3=16 \
  time/nlim=2 time/tlim=1.0e99 time/ncycle_out=2 \
  output1/dcycle=1 output2/dcycle=2 \
  nrfld/fgmres_threshold=1e-8 nrfld/nr_threshold=1e-8 \
  > "$run/stdout.log" 2> "$run/stderr.log"
grep -q 'solver=fgmres' "$run/stdout.log"
grep -q 'preconditioner=mg_vcycle' "$run/stdout.log"
grep -q 'Terminating on cycle limit' "$run/stdout.log"
! grep -q 'FATAL ERROR' "$run/stdout.log" "$run/stderr.log"
echo PASS > "$run/status"
echo "PASS Lis-free implicit FGMRES/MG default"
