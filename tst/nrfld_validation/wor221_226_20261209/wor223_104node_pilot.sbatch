#!/usr/bin/env bash
# 104-node maximum-account sizing/convergence pilot, identical ideal weak source/input.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=104
#SBATCH --ntasks=11648
#SBATCH --ntasks-per-node=112
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=115G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor223_104pilot
#SBATCH --output=/work/mizutaniks/wor221_226_20261209/jobs/wor223_104pilot_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT=1
base=/work/mizutaniks/fld_postmerge_perf_20261206
root=/work/mizutaniks/wor221_226_20261209
run=$root/output/wor223_104pilot_job${SLURM_JOB_ID}
test "$SLURM_NTASKS" -eq 11648
mkdir "$run"
cp "$0" "$run/job_script.sbatch"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
sha256sum "$base/athinput.weak64" "$base/bin/mhd_fld" "$base/src.sha256" \
  > "$run/input_binary_source.sha256"
printf 'base_commit=54494e9ee31c8abf87e2a7b9429748516383dd5d\nbase_src_tree=62db17d416cd7f2e733b134d95f939a7c33746cf\n' \
  > "$run/fixed_source_assertion.txt"
srun --mpi=pmi2 -N 104 -n 11648 --ntasks-per-node=112 hostname \
  | sort | uniq -c > "$run/placement.txt"
test "$(wc -l < "$run/placement.txt")" -eq 104
cat > "$run/rank_wrapper.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
exec /usr/bin/time -f 'elapsed_s=%e maxrss_kb=%M' \
  -o "resources_rank${SLURM_PROCID}.txt" "$@"
SH
chmod +x "$run/rank_wrapper.sh"
cd "$run"
date -Ins > start.txt
srun --mpi=pmi2 --cpu-bind=cores -N 104 -n 11648 --ntasks-per-node=112 \
  "$run/rank_wrapper.sh" "$base/bin/mhd_fld" \
  -i "$base/athinput.weak64" \
  mesh/nx1=448 mesh/nx2=256 mesh/nx3=26624 \
  mesh/x1max=7 mesh/x2max=4 mesh/x3max=416 \
  time/nlim=3 time/tlim=1.0e99 problem/dt=1.0e-4 \
  performance/enabled=true performance/warmup=1 \
  output1/dcycle=1000000 output2/dcycle=-1 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
! grep -Eq 'FATAL ERROR|accepted_relaxed|backtracking_exhausted' stdout.log stderr.log
test "$(find . -maxdepth 1 -name 'performance_rank*.json' | wc -l)" -eq 11648
python3 - <<'PY'
import math
import re
from pathlib import Path

lines = Path('stdout.log').read_text(errors='replace').splitlines()
tag = lambda line: dict(re.findall(r'([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)', line))
nonlinear = [tag(s) for s in lines if s.startswith('[NR] status=') and 'stage=0' in s]
linear = [tag(s) for s in lines if s.startswith('[LINEAR_FGMRES] ')]
assert len(nonlinear) == 3, f'expected 3 physical Newton solves, got {len(nonlinear)}'
assert len(linear) >= 3, f'expected at least 3 true linear residuals, got {len(linear)}'
for item in nonlinear:
    assert item['status'] == 'converged', item
    assert int(item['cycle']) in (0, 1, 2), item
    assert math.isfinite(float(item['final_l2'])) and float(item['final_l2']) <= 1e-8, item
    assert math.isfinite(float(item['final_max'])) and float(item['final_max']) <= 1e-8, item
for item in linear:
    assert math.isfinite(float(item['relative_residual'])), item
    assert float(item['relative_residual']) <= float(item['target']), item
Path('numerical_gate.txt').write_text(
    f'physical_newton_solves={len(nonlinear)} true_linear_solves={len(linear)} '
    f'max_true_linear_residual={max(float(x["relative_residual"]) for x in linear):.16e}\n')
PY
date -Ins > complete.txt
