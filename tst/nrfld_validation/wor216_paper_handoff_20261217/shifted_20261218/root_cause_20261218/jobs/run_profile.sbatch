#!/usr/bin/env bash
#SBATCH --job-name=w216_profile
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=224
#SBATCH --ntasks-per-node=224
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor216_shifted_root_cause_20261218/profile_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh || :
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm OMP_NUM_THREADS=1
export ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY=0
root=/work/mizutaniks/wor216_shifted_root_cause_20261218
binary="$root/guard/source/bin/athena"
position="${POSITION:?POSITION required}"
for repeat in 1 2 3; do
  if (( repeat == 2 )); then grids=(s64 s32); modes=(guarded tangent_off tangent_on);
  else grids=(s32 s64); modes=(tangent_on tangent_off guarded); fi
  for grid in "${grids[@]}"; do
    for mode in "${modes[@]}"; do
      key="${position}_${grid}_${mode}_r${repeat}"
      dir="$root/profile_runs/$key"
      [[ -f "$dir/status.txt" ]] && continue
      mkdir -p "$dir"
      cp "$root/profile_inputs/${position}_${grid}.in" "$dir/input.used"
      if [[ "$mode" == tangent_off ]]; then
        export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=0
        unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :
      elif [[ "$mode" == guarded ]]; then
        export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
        export ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE=1
      else
        export ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=1
        unset ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE || :
      fi
      env | grep -E '^(ATHENA_|OMP_)' | sort > "$dir/environment.txt"
      sha256sum "$dir/input.used" "$binary" > "$dir/hashes.txt"
      echo "begin $key $(date -u +%FT%TZ) $(hostname)"
      if ( cd "$dir" && /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o time.txt \
           mpirun -outfile-pattern 'mpi-%r.log' -np 64 \
           "$binary" -i input.used -d . > run.log 2>&1 ); then
        rc=0
      else
        rc=$?
      fi
      if (( rc != 0 )) || [[ ! -f "$dir/mpi-0.log" ]] ||
         grep -q 'FATAL ERROR' "$dir/mpi-0.log" ||
         [[ $(find "$dir" -name '*.fields.*.athdf' | wc -l) -ne 2 ]] ||
         [[ $(find "$dir" -name 'performance_rank*.json' | wc -l) -ne 64 ]]; then
        echo "invalid returncode=$rc" > "$dir/status.txt"
        echo "invalid $key returncode=$rc" >&2
        continue
      fi
      echo returncode=0 > "$dir/status.txt"
      echo "done $key $(date -u +%FT%TZ)"
    done
  done
done
