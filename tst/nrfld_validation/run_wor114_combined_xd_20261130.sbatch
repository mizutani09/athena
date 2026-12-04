#!/bin/bash
# XD2000 short integration gate for one source tree and both paper applications.
# The staged XD worktree must have src/ tree 0b767cd6dd94737badb18ac0af2f27ff40066133.
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=110G
#SBATCH --time=00:20:00
#SBATCH --job-name=wor114_combined
#SBATCH --output=/work/mizutaniks/wor114/combined_gate_%j.log
set -euo pipefail

root=/work/mizutaniks/wor114
source_dir=$root/source_solar_unified_candidate
out=$root/combined_gate_${SLURM_JOB_ID}
solar_data=/work/mizutaniks/wor91/data
collapse_data=/work/mizutaniks/wor183/source_collapse_mgfast_min5/data
solar_input=$root/solar_smoke_input
collapse_input=$source_dir/inputs/radiation/athinput.protostellar_firstcore_tabular_v1
mkdir -p "$out"

source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export I_MPI_PMI_LIBRARY=/lib64/libpmi2.so OMP_NUM_THREADS=1
unset ATHENA_PERFORMANCE_ENABLED ATHENA_PERFORMANCE_SUPPRESS_FINAL_OUTPUT LD_PRELOAD || true

src_tree=$(cd "$source_dir" && tree=$(git write-tree) && git rev-parse "$tree:src")
test "$src_tree" = 0b767cd6dd94737badb18ac0af2f27ff40066133
echo "$src_tree" > "$out/src_tree.txt"
sha256sum "$solar_input" "$collapse_input" \
  "$solar_data/AthenaNataEosTable_solar_deep.tab" \
  "$solar_data/opacity_table_rhoT_3p0_6p3.h5" \
  "$solar_data/solar_initial_profile.dat" \
  "$collapse_data/eos/protostellar_tomida2015_material.tab" \
  "$collapse_data/opacity/protostellar_semenov2003_nrm_c_a.h5" > "$out/assets.sha256"

cd "$source_dir"
python3 configure.py --prob=simple_convection_lhllc_fld --coord=cartesian \
  --eos=general/eos_table --flux=lhllc -nrmgfld -hdf5 -h5double -mpi \
  --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3 > "$out/solar_configure.log" 2>&1
make -j8 > "$out/solar_build.log" 2>&1
cp bin/athena "$out/athena_solar"
sha256sum "$out/athena_solar" > "$out/solar_binary.sha256"

for mode in default false true; do
  run=$out/solar_$mode
  mkdir -p "$run/out"
  ln -s "$solar_data" "$run/data"
  cp "$solar_input" "$run/athinput"
  if [[ $mode != default ]]; then
    sed -i "/^<problem>/a reconstruct_top_face_opacity = $mode" "$run/athinput"
  fi
  cd "$run"
  srun --mpi=pmi2 -N1 -n2 --ntasks-per-node=2 "$out/athena_solar" \
    -i "$run/athinput" -d "$run/out" \
    > stdout.log 2> stderr.log
  grep -q 'Terminating on cycle limit' stdout.log
  if grep -q 'FATAL ERROR\|accepted_relaxed' stdout.log stderr.log; then exit 1; fi
done

source "$source_dir/examples/protostellar_firstcore_v1/env.sh"
cd "$source_dir"
python3 configure.py --prob=protostellar_core_fld --coord=cartesian \
  --eos=general/eos_table -b --grav=mg -nrmgfld --flux=hlld_fld \
  --nscalars=1 -hdf5 -h5double -mpi --cxx=icpx --mpiccmd=mpiicpx \
  --cflag=-O3 > "$out/collapse_configure.log" 2>&1
make -j8 > "$out/collapse_build.log" 2>&1
cp bin/athena "$out/athena_collapse"
sha256sum "$out/athena_collapse" > "$out/collapse_binary.sha256"

run=$out/collapse
mkdir -p "$run/out"
ln -s "$collapse_data" "$run/data"
cd "$run"
srun --mpi=pmi2 -N1 -n2 --ntasks-per-node=2 "$out/athena_collapse" \
  -i "$collapse_input" -d "$run/out" time/nlim=1 time/ncycle_out=1 \
  > stdout.log 2> stderr.log
grep -q 'Terminating on cycle limit' stdout.log
if grep -q 'FATAL ERROR\|accepted_relaxed' stdout.log stderr.log; then exit 1; fi

python3 - "$out" <<'PY'
from pathlib import Path
import json
import re
import sys
import numpy as np
sys.path.insert(0, '/work/mizutaniks/wor183')
from compare_wor187_fields import compare_file, history

root = Path(sys.argv[1])
def latest(directory, kind, minimum=2):
    matches = sorted(directory.glob(f'*.{kind}.*.athdf'))
    assert len(matches) >= minimum, (directory, kind, matches)
    return matches[-1]

def status(directory):
    log = (directory/'stdout.log').read_text()
    values = re.findall(r'\[NR\] status=([^\s]+)', log)
    assert values.count('converged') >= 2 or directory.name == 'collapse', values
    assert 'FATAL ERROR' not in log and 'Terminating on cycle limit' in log
    return values

def linear_true_residuals(directory):
    log = (directory/'stdout.log').read_text()
    rows = []
    for line in log.splitlines():
        if not line.startswith('[LINEAR_FGMRES] '):
            continue
        fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
        value = float(fields['relative_residual'])
        target = float(fields['target'])
        cap = float(fields['inexact_cap']) if fields['inexact_accept'] == '1' else target
        assert np.isfinite(value) and value <= cap * (1.0 + 1e-12), (directory, line)
        assert fields['precision_floor_accept'] == '0' and fields['roundoff_accepted'] == '0'
        rows.append({'residual': value, 'target': target, 'accepted_cap': cap,
                     'inexact_accept': fields['inexact_accept'] == '1'})
    assert rows, directory
    return rows

solar = {}
enabled_changes = False
for kind in ('prim_full', 'uov_full'):
    a = latest(root/'solar_default/out', kind)
    b = latest(root/'solar_false/out', kind)
    c = latest(root/'solar_true/out', kind)
    same = compare_file(a, b)
    changed = compare_file(a, c)
    assert all(v['max_abs'] == 0.0 for v in same['variables'].values()), kind
    enabled_changes |= any(v['max_abs'] > 0.0 for v in changed['variables'].values())
    solar[kind] = {'default_false': same, 'default_true': changed}
assert enabled_changes
for mode in ('default', 'false', 'true'):
    solar[mode+'_status'] = status(root/f'solar_{mode}')
    solar[mode+'_linear_true_residuals'] = linear_true_residuals(root/f'solar_{mode}')

prior = Path('/work/mizutaniks/wor114/unified_b0_351715/unified/out')
collapse = {}
for kind in ('prim', 'fld'):
    # FLD writes one initial snapshot for this one-cycle input; prim writes two.
    minimum = 1 if kind == 'fld' else 2
    a = latest(prior, kind, minimum)
    b = latest(root/'collapse/out', kind, minimum)
    comparison = compare_file(a, b)
    collapse[kind] = comparison
    for name, value in comparison['variables'].items():
        if name in ('rho', 'press', 'Er'):
            assert value['max_relative_to_field_scale'] < 1e-9, (name, value)
        assert value['nonfinite_cells'] == 0, name
base_history = history(next(prior.glob('*.hst')))
new_history = history(next((root/'collapse/out').glob('*.hst')))
assert base_history.shape == new_history.shape
for column in (2, 9):  # mass, total energy; Lz is cancellation dominated
    left, right = base_history[-1, column], new_history[-1, column]
    assert abs(left-right)/max(abs(left), abs(right), 1.0) < 1e-9, column
collapse['history_mass_total_energy'] = [
    {'base': float(base_history[-1, i]), 'candidate': float(new_history[-1, i])}
    for i in (2, 9)]
collapse['status'] = status(root/'collapse')
collapse['linear_true_residuals'] = linear_true_residuals(root/'collapse')
report = {'source_tree': (root/'src_tree.txt').read_text().strip(),
          'solar': solar, 'collapse': collapse}
(root/'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'path': str(root/'comparison.json'),
                  'collapse_binary': (root/'collapse_binary.sha256').read_text().strip(),
                  'solar_binary': (root/'solar_binary.sha256').read_text().strip()}, indent=2))
PY
touch "$out/complete"
