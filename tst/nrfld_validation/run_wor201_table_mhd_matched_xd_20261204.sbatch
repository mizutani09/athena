#!/bin/bash
# Short matched table-EOS MHD vs MHD+FLD benchmark on XD2000.
# Submit after checking out this branch at /work/mizutaniks/wor201/source.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=40G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor201_table_mhd
#SBATCH --output=/work/mizutaniks/wor201/job_%j.out

set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1

source_dir=/work/mizutaniks/wor201/source
root=/work/mizutaniks/wor201/table_${SLURM_JOB_ID}
build_dir="$root/build_source"
eos=/work/mizutaniks/wor183/paper64_build/source_nr/data/eos/protostellar_tomida2015_material.tab
opacity=/work/mizutaniks/wor183/paper64_build/source_nr/data/opacity/protostellar_semenov2003_nrm_c_a.h5
input="$source_dir/inputs/radiation/athinput.nrfld_performance_table_64"
mkdir -p "$root/bin"
git -C "$source_dir" rev-parse HEAD > "$root/source_commit.txt"
git -C "$source_dir" rev-parse HEAD:src > "$root/source_tree.txt"
sha256sum "$input" "$eos" "$opacity" "$source_dir/src/pgen/nrfld_performance_table.cpp" > "$root/inputs.sha256"
module list 2> "$root/modules.log"

mkdir -p "$build_dir"
git -C "$source_dir" archive HEAD | tar -x -C "$build_dir"
cd "$build_dir"
for variant in mhd mhd_fld; do
  args=(--prob=nrfld_performance_table --eos=general/eos_table -b
        --flux=hlld -mpi -hdf5 -h5double --cxx=icpx --mpiccmd=mpiicpx
        --cflag=-qno-openmp-simd)
  if [[ "$variant" == mhd_fld ]]; then
    args=(--prob=nrfld_performance_table --eos=general/eos_table -b
          --flux=hlld_fld -nrmgfld -mpi -hdf5 -h5double
          --cxx=icpx --mpiccmd=mpiicpx --cflag=-qno-openmp-simd)
  fi
  python3 configure.py "${args[@]}" > "$root/configure_${variant}.log"
  make clean > "$root/clean_${variant}.log"
  make -j8 > "$root/build_${variant}.log" 2>&1
  cp bin/athena "$root/bin/$variant"
  sha256sum "$root/bin/$variant" > "$root/bin/${variant}.sha256"
  srun --mpi=pmi2 -n 1 "$root/bin/$variant" -c > "$root/bin/${variant}.config.txt"
done

# Per-rank /usr/bin/time records the executable's own MaxRSS, not srun's.
cat > "$root/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$root/rank_wrapper.sh"

run_case() {
  local variant=$1 ranks=$2 rep=$3
  local fx=1 fy=1 fz=1
  if (( ranks == 8 )); then fx=2; fy=2; fz=2; fi
  local run="$root/${variant}_p${ranks}_r${rep}"
  mkdir -p "$run"
  cd "$run"
  srun --mpi=pmi2 --cpu-bind=cores -n "$ranks" --ntasks-per-node="$ranks" \
    "$root/rank_wrapper.sh" "$root/bin/$variant" -i "$input" \
    mesh/nx1=$((64*fx)) mesh/nx2=$((64*fy)) mesh/nx3=$((64*fz)) \
    mesh/x1max="$fx" mesh/x2max="$fy" mesh/x3max="$fz" \
    time/nlim=16 time/tlim=1.0e99 time/ncycle_out=1000000 \
    time/cfl_number=0.3 problem/dt=1.0e-4 \
    hydro/eos_file_name="$eos" \
    fld/opacity_table_file="$opacity" problem/opacity_mode=table \
    performance/enabled=true performance/warmup=1 \
    output1/dcycle=1000000 output2/dcycle=1000000 \
    output3/dcycle=1000000 output3/variable=prim > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  ! grep -q 'FATAL ERROR\|accepted_relaxed' stdout.log
  test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq "$ranks"
}

# Alternate variants to reduce temporal node-state bias.
for ranks in 1 8; do
  for rep in 0 1 2; do
    run_case mhd "$ranks" "$rep"
    run_case mhd_fld "$ranks" "$rep"
  done
done

python3 "$source_dir/tst/nrfld_validation/summarize_wor201_matched.py" "$root"
touch "$root/complete"
