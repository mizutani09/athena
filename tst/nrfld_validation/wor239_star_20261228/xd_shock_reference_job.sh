#!/usr/bin/env bash
# High-resolution variable-lambda B/C shock reference on XD2000.
#SBATCH --job-name=wor239_ref
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor239_perf_20261229/ref_%j.out
set -euo pipefail
root=/work/mizutaniks/wor239_perf_20261229
source_dir="$root/source"
run_root="$root/ref_${SLURM_JOB_ID}"
mkdir -p "$run_root"
cd "$source_dir"
export OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="/work/opt/intel/oneapi/mpi/2021.15/lib:${LD_LIBRARY_PATH:-}"
group=${WOR239_REF_GROUP:-low}
if [[ $group == low ]]; then
  python3 configure.py --prob=nrfld_shock_tube --eos=adiabatic -nrmgfld \
    -hdf5 -h5double -mpi --flux=hllc --cxx=icpx --mpiccmd=mpiicpx \
    > "$run_root/config.log"
  make -j8 > "$run_root/build.log" 2>&1
  cp bin/athena "$run_root/athena"
  binary="$run_root/athena"
  ns='512 1024'
else
  binary=${WOR239_REF_BINARY:?Set binary built by the low-resolution job}
  ns='2048'
fi
sha256sum "$binary" > "$run_root/binary.sha256"
ldd "$binary" > "$run_root/libraries.txt"
grep -q 'libmpi.so.12 => /work/opt/intel/oneapi/mpi/2021.15/lib/' \
  "$run_root/libraries.txt"
printf 'job=%s group=%s source=%s binary=%s\n' \
  "$SLURM_JOB_ID" "$group" "$(git rev-parse HEAD)" "$binary"
awk '/^<fld>/{print; print "radiation_star_state = B";
  print "radiation_star_diagnostics = true";
  print "include_mixed_frame_terms = true";
  print "mixed_frame_transport = true"; next}
  /^<problem>/{print; print "wor239_Er0_L_code = 2";
  print "wor239_Er0_R_code = 0.5"; next}
  {print}' inputs/radiation/athinput.nrfld_shock_tube > "$run_root/input"
for n in $ns; do
  width=$(awk -v n="$n" 'BEGIN{printf "%.17g",4/n}')
  slice=$(awk -v n="$n" 'BEGIN{printf "%.17g",2/n}')
  for mode in B C; do
    dir="$run_root/n${n}_${mode}"
    mkdir -p "$dir"
    srun --ntasks=2 --cpus-per-task=4 --cpu-bind=cores "$binary" \
      -i "$run_root/input" -d "$dir" "job/problem_id=wor239_ref_${mode}" \
      "mesh/nx1=$n" mesh/nx2=4 mesh/nx3=4 \
      mesh/x2min=0 "mesh/x2max=$width" mesh/x3min=0 "mesh/x3max=$width" \
      meshblock/nx1=4 meshblock/nx2=4 meshblock/nx3=4 \
      "output2/x2_slice=$slice" "output2/x3_slice=$slice" \
      "output3/x2_slice=$slice" "output3/x3_slice=$slice" \
      output1/dcycle=10000 output2/dt=0.001 output3/dt=0.001 \
      time/ncycle_out=10000 time/nlim=1000 time/tlim=0.001 \
      time/cfl_number=0.005 \
      problem/v0_L=0 problem/v0_R=0 \
      problem/rho0_L=1e-5 problem/rho0_R=1e-5 \
      problem/T0_L=1.5e6 problem/T0_R=3e5 \
      fld/const_opacity_P=1e-20 fld/const_opacity_R=0.01 \
      fld/include_radiation_force=true "fld/radiation_star_state=$mode" \
      > "$dir/run.log" 2>&1
    grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$dir/run.log"
    grep -q 'Terminating on time limit' "$dir/run.log"
    test -s "$dir/wor239_ref_${mode}.prim_x_slice.00001.athdf"
    printf 'completed n=%s mode=%s\n' "$n" "$mode"
  done
done
printf 'completed job=%s output=%s\n' "$SLURM_JOB_ID" "$run_root"
