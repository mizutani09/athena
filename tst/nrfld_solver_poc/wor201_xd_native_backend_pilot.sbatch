#!/usr/bin/env bash
# Short XD2000 comparison of native and optional Lis Schur backends.
# The source/binary are staged in a separate WOR-201 directory on XD2000.
#SBATCH --job-name=wor201_native_pilot
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=20G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor201-native-backend-20261203/native_pilot_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so
export OMP_NUM_THREADS=1
ulimit -c 0

root=/work/mizutaniks/wor201-native-backend-20261203
test "$(git -C "$root/source" rev-parse HEAD)" = "$WOR201_SOURCE_SHA"
sha256sum -c "$root/sample-build.sha256"
binary="$root/sample-athena"
mesh=${WOR201_MESH:-32}
block=$((mesh/2))
method_set=${WOR201_METHOD_SET:-jacobi}
case "$method_set" in
  jacobi) methods=(native_fgmres native_bicgstab lis_fgmres);;
  mg) methods=(native_fgmres_mg native_bicgstab lis_fgmres_mg);;
  *) echo "Unknown WOR201_METHOD_SET=$method_set" >&2; exit 2;;
esac
runroot="$root/runs/native_pilot_${method_set}_${mesh}_${SLURM_JOB_ID}"
mkdir -p "$runroot"
input="$runroot/athinput"
cp "$root/source/inputs/radiation/athinput.nrfld_lis_performance_ideal_64" "$input"
cat >> "$input" <<'EOF'
<nrfld>
linear_preconditioner = jacobi
lis_preconditioner = jacobi
EOF
sha256sum "$binary" "$input" > "$runroot/manifest.sha256"

failed=0
for method in "${methods[@]}"; do
  case "$method" in
    native_fgmres) solver=fgmres; pc=jacobi;;
    native_fgmres_mg) solver=fgmres; pc=mg_vcycle;;
    native_bicgstab) solver=bicgstab; pc=jacobi;;
    lis_fgmres) solver=lis_user; pc=jacobi;;
    lis_fgmres_mg) solver=lis_user; pc=mg_vcycle;;
  esac
  run="$runroot/$method"
  mkdir -p "$run"
  srun --mpi=pmi2 --cpu-bind=cores -N 1 -n 8 --ntasks-per-node=8 \
    /usr/bin/time -f 'WOR201_TIME %e %M' "$binary" -i "$input" -d "$run" \
    mesh/nx1="$mesh" mesh/nx2="$mesh" mesh/nx3="$mesh" \
    meshblock/nx1="$block" meshblock/nx2="$block" meshblock/nx3="$block" \
    time/nlim=2 time/tlim=1.0e99 time/ncycle_out=2 \
    output1/dcycle=1 output2/dcycle=2 \
    nrfld/linear_solver="$solver" nrfld/fgmres_threshold=1e-8 \
    nrfld/linear_preconditioner="$pc" nrfld/lis_preconditioner="$pc" \
    nrfld/nr_threshold=1e-8 > "$run/stdout.log" 2> "$run/stderr.log" || {
      echo "FAIL $method (srun)"; echo FAIL > "$run/status"; failed=1; continue;
    }
  if grep -q 'Terminating on cycle limit' "$run/stdout.log" \
     && ! grep -q 'FATAL ERROR' "$run/stdout.log" "$run/stderr.log"; then
    echo "PASS $method"; echo PASS > "$run/status"
  else
    echo "FAIL $method (convergence)"; echo FAIL > "$run/status"; failed=1
  fi
done
touch "$runroot/complete"
exit "$failed"
