#!/bin/bash
# Table-EOS/opacity matched control using final solver and old PGen-only overlay.
# Submit after build_table_overlay_pilot.sbatch passes.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=2
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:08:00
#SBATCH --job-name=postmerge_table_match
#SBATCH --output=/work/mizutaniks/fld_postmerge_perf_20261206/table_overlay/matched_table_%j.out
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
job=$base/matched_table_${SLURM_JOB_ID}
input=$base/athinput.nrfld_performance_table_64
eos=/work/mizutaniks/wor183/paper64_build/source_nr/data/eos/protostellar_tomida2015_material.tab
opacity=/work/mizutaniks/wor183/paper64_build/source_nr/data/opacity/protostellar_semenov2003_nrm_c_a.h5
mkdir -p "$job"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
sha256sum "$input" "$eos" "$opacity" "$base/nrfld_performance_table.cpp" \
  "$base/bin/mhd" "$base/bin/mhd_fld" > "$job/input_binary.sha256"
srun --mpi=pmi2 -N 1 -n 8 hostname | sort | uniq -c > "$job/placement.txt"

cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"

for ranks in 1 8; do
  for rep in 0 1 2; do
    for variant in mhd mhd_fld; do
      run=$job/${variant}_p${ranks}_r${rep}
      mkdir -p "$run"
      cd "$run"
      date -Ins > start.txt
      if (( ranks == 1 )); then
        nx=64; xmax=1
      else
        nx=128; xmax=2
      fi
      srun --mpi=pmi2 --cpu-bind=cores -N 1 -n "$ranks" \
        "$job/rank_wrapper.sh" "$base/bin/$variant" -i "$input" \
        mesh/nx1="$nx" mesh/nx2="$nx" mesh/nx3="$nx" \
        mesh/x1max="$xmax" mesh/x2max="$xmax" mesh/x3max="$xmax" \
        time/nlim=16 time/tlim=1.0e99 time/ncycle_out=1000000 \
        time/cfl_number=0.3 problem/dt=1.0e-5 \
        hydro/eos_file_name="$eos" fld/opacity_table_file="$opacity" \
        problem/opacity_mode=table \
        performance/enabled=true performance/warmup=1 \
        output1/dcycle=1000000 output2/dcycle=1000000 \
        output3/dcycle=1000000 output3/variable=prim \
        > stdout.log 2> stderr.log
      date -Ins > end.txt
      grep -q 'Terminating on cycle limit' stdout.log
      ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
      test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" \
        -eq "$ranks"
    done
  done
done
date -Ins > "$job/complete.txt"
