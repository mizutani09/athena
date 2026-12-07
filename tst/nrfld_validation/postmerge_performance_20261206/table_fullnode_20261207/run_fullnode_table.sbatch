#!/bin/bash
# Submit with --nodes=2 --ntasks=224 for one active node or
# --nodes=20 --ntasks=2240 for twenty active nodes. One node is exclusive
# within the two-node M-test-a allocation, matching the accepted weak runs.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:30:00
set -euo pipefail
nodes=${1:?active node count required}
case "$nodes" in 1|5|20) ;; *) exit 2;; esac
ranks=$((112*nodes))
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1
export ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
base=/work/mizutaniks/fld_postmerge_perf_20261206
root=$base/table_fullnode_20261207
input=$base/table_overlay/athinput.nrfld_performance_table_64
eos=/work/mizutaniks/wor183/paper64_build/source_nr/data/eos/protostellar_tomida2015_material.tab
opacity=/work/mizutaniks/wor183/paper64_build/source_nr/data/opacity/protostellar_semenov2003_nrm_c_a.h5
job=$root/table_n${nodes}_${SLURM_JOB_ID}
mkdir -p "$job"
module list 2> "$job/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$job/slurm_job.txt"
srun --mpi=pmi2 -N "$nodes" -n "$ranks" --ntasks-per-node=112 hostname \
  | sort | uniq -c > "$job/placement.txt"
sha256sum "$input" "$eos" "$opacity" "$base/table_overlay/nrfld_performance_table.cpp" \
  "$base/table_overlay/bin/mhd" "$base/table_overlay/bin/mhd_fld" "$base/src.sha256" \
  > "$job/input_source_binary.sha256"
cat > "$job/rank_wrapper.sh" <<'SH'
#!/bin/bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$job/rank_wrapper.sh"
date -Ins > "$job/start.txt"
for rep in 0 1 2; do
  for variant in mhd mhd_fld; do
    run=$job/${variant}_r${rep}
    mkdir -p "$run"
    cd "$run"
    date -Ins > start.txt
    srun --mpi=pmi2 --cpu-bind=cores -N "$nodes" -n "$ranks" \
      --ntasks-per-node=112 "$job/rank_wrapper.sh" \
      "$base/table_overlay/bin/$variant" -i "$input" \
      mesh/nx1=448 mesh/nx2=256 mesh/nx3=$((256*nodes)) \
      mesh/x1max=7 mesh/x2max=4 mesh/x3max=$((4*nodes)) \
      time/nlim=16 time/tlim=1.0e99 time/ncycle_out=1000000 \
      time/cfl_number=0.3 problem/dt=1.0e-5 \
      hydro/eos_file_name="$eos" fld/opacity_table_file="$opacity" \
      problem/opacity_mode=table performance/enabled=true performance/warmup=1 \
      output1/dcycle=1000000 output2/dcycle=-1 output3/dcycle=-1 \
      > stdout.log 2> stderr.log
    date -Ins > end.txt
    grep -q 'Terminating on cycle limit' stdout.log
    ! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log
    test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" \
      -eq "$ranks"
  done
done
date -Ins > "$job/complete.txt"
