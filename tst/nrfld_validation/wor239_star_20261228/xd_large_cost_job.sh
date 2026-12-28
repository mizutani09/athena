#!/usr/bin/env bash
# WOR-239: larger paired B/C timings with phase and Riemann breakdown.
#SBATCH --job-name=wor239_large_cost
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=/work/mizutaniks/wor239_perf_20261229/large_%j.out
set -euo pipefail
root=/work/mizutaniks/wor239_perf_20261229
cd "$root/source"
run_root="$root/large_${SLURM_JOB_ID}"
mkdir -p "$run_root"
export OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="/work/opt/intel/oneapi/mpi/2021.15/lib:${LD_LIBRARY_PATH:-}"
nx1=${WOR239_NX1:-128}
nx2=${WOR239_NX2:-32}
nx3=${WOR239_NX3:-16}
tlim=${WOR239_TLIM:-0.1}
amp=${WOR239_AMP:-0.5}
repeats=${WOR239_REPEATS:-4}
breakdown=${WOR239_BREAKDOWN:-true}
printf 'job=%s source=%s grid=%sx%sx%s tlim=%s amp=%s repeats=%s\n' \
  "$SLURM_JOB_ID" "$(git rev-parse HEAD)" "$nx1" "$nx2" "$nx3" "$tlim" "$amp" "$repeats"
python3 configure.py --prob=nrfld_sound --eos=adiabatic -nrmgfld \
  -hdf5 -h5double -mpi --flux=hllc --cxx=icpx --mpiccmd=mpiicpx \
  > "$run_root/config.log"
make -j8 > "$run_root/build.log" 2>&1
cp bin/athena "$run_root/athena"
sha256sum "$run_root/athena" > "$run_root/binary.sha256"
ldd "$run_root/athena" > "$run_root/libraries.txt"
grep -q 'libmpi.so.12 => /work/opt/intel/oneapi/mpi/2021.15/lib/' \
  "$run_root/libraries.txt"
awk -v breakdown="$breakdown" '/^<fld>/{print; print "radiation_star_state = B";
  print "include_mixed_frame_terms = true";
  print "mixed_frame_transport = true"; next}
  /^<problem>/{print; print "wor239_acoustic = false";
  print "wor239_nonlinear_simple_wave = true";
  print "wor239_erad0 = 2.0"; next}
  {print} END{print "\n<performance>\nenabled = true\nwarmup = 5\nwor239_flux_breakdown = " breakdown}' \
  inputs/radiation/athinput.nrfld_sound > "$run_root/input"
width2=$(awk -v n="$nx2" -v m="$nx1" 'BEGIN{printf "%.17g",n/m}')
width3=$(awk -v n="$nx3" -v m="$nx1" 'BEGIN{printf "%.17g",n/m}')
slice2=$(awk -v n="$nx2" -v m="$nx1" 'BEGIN{printf "%.17g",n/(2*m)}')
slice3=$(awk -v n="$nx3" -v m="$nx1" 'BEGIN{printf "%.17g",n/(2*m)}')
for ((r=0;r<repeats;r++)); do
  if (( r % 2 == 0 )); then order='B C'; else order='C B'; fi
  for mode in $order; do
    dir="$run_root/r${r}_${mode}"
    mkdir -p "$dir"
    srun --ntasks=2 --cpus-per-task=4 --cpu-bind=cores "$run_root/athena" \
      -i "$run_root/input" -d "$dir" "job/problem_id=wor239_large_${mode}" \
      "mesh/nx1=$nx1" "mesh/nx2=$nx2" "mesh/nx3=$nx3" \
      mesh/x2min=0 "mesh/x2max=$width2" mesh/x3min=0 "mesh/x3max=$width3" \
      meshblock/nx1=16 meshblock/nx2=16 meshblock/nx3=16 \
      "output2/x2_slice=$slice2" "output2/x3_slice=$slice3" \
      "output3/x2_slice=$slice2" "output3/x3_slice=$slice3" \
      output1/dcycle=10000 output2/dcycle=10000 output3/dcycle=10000 \
      time/ncycle_out=10000 time/cfl_number=0.08 "time/tlim=$tlim" time/nlim=10000 \
      "problem/amp=$amp" problem/kappa_P=1e-20 problem/kappa_R=1e20 \
      fld/include_radiation_force=true "fld/radiation_star_state=$mode" \
      > "$dir/run.log" 2>&1
    grep -q "\[WOR239_STAR_CONFIG\] mode=$mode " "$dir/run.log"
    grep -q 'Terminating on time limit' "$dir/run.log"
    test -s "$dir/performance_rank0.json"
    test -s "$dir/performance_rank1.json"
    if [[ $breakdown == true ]]; then
      test -s "$dir/wor239_cost_rank0.json"
      test -s "$dir/wor239_cost_rank1.json"
    fi
    printf 'completed repeat=%s mode=%s\n' "$r" "$mode"
  done
done
printf 'completed job=%s output=%s\n' "$SLURM_JOB_ID" "$run_root"
