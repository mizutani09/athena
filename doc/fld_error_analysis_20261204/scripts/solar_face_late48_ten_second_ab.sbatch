#!/usr/bin/env bash
# Same published 48 km t=97000 s restart, 10 s top-face opacity on/off control.
# Submit once per RECONSTRUCT mode; do not alter the production restart or source.
#SBATCH --job-name=fld_face_late10
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/solar_face_late10_%j.out

set -euo pipefail
: "${RECONSTRUCT:?Set RECONSTRUCT=on or off}"
case "$RECONSTRUCT" in on) reconstruct=true;; off) reconstruct=false;; *) exit 2;; esac

if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module use /work/opt/intel/modulefiles /work/opt/local_oneapi/modulefiles
module load umf/1.0.2 PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
for var in CPATH LIBRARY_PATH LD_LIBRARY_PATH; do
  IFS=: read -r -a entries <<< "${!var:-}"
  filtered=()
  for entry in "${entries[@]}"; do
    case "$entry" in /work/opt/local/miniconda3/*) ;; *) filtered+=("$entry") ;; esac
  done
  export "$var=$(IFS=:; printf '%s' "${filtered[*]}")"
done
export OMP_NUM_THREADS=1 I_MPI_PMI_LIBRARY=/lib64/libpmi2.so

root=/work/mizutaniks/wor91
audit="$root/fld_error_audit_20261204"
binary="$audit/solar_face48_src/bin/athena"
input="$root/thermal_relax_20261116/athinput.hd3.refine48"
eos="$root/eos_material_20261120/AthenaNataMaterialEosTable_solar_deep.tab"
opacity="$root/data/opacity_table_rhoT_3p0_6p3.h5"
seed="$root/eos_material_20261120/refine_campaign_20261120/long48_344424/out/wor91_material48_long_344424.final.rst"
run="$audit/solar_face_late10_48_${RECONSTRUCT}_${SLURM_JOB_ID}"
mkdir -p "$run/out"
sha256sum "$binary" "$input" "$seed" "$eos" "$opacity" > "$run/inputs.sha256"
printf 'resolution=48\nreconstruct=%s\nseed=%s\n' "$RECONSTRUCT" "$seed" > "$run/result.txt"
cd "$root"
srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
  "$binary" -r "$seed" -i "$input" -d "$run/out" -t 00:25:00 \
  "job/problem_id=solar_face_late10_48_${RECONSTRUCT}_${SLURM_JOB_ID}" \
  "hydro/eos_file_name=$eos" \
  problem/bottom_bc_mode=rempel_hd2 problem/bottom_heating_cgs=0 \
  problem/PBND=235.97589 problem/s_in_from_profile=false problem/s_in=1.6625e9 \
  "problem/reconstruct_top_face_opacity=$reconstruct" problem/rad_top_alpha=0.56 \
  problem/refine_all_one_level=false nrfld/nr_threshold=5e-6 \
  output1/dt=0.1 output1/next_time=97000.1 \
  output2/dt=100000 output2/next_time=100000 \
  output3/dt=100000 output3/next_time=100000 \
  output4/dt=100000 output4/next_time=100000 \
  output5/dt=100000 output5/next_time=100000 \
  output6/dt=100000 output6/next_time=100000 \
  output7/dt=100000 output7/next_time=100000 \
  time/tlim=97010.02 time/nlim=1591000 > "$run/run.log" 2>&1
grep -q '^Terminating on time limit' "$run/run.log"
test -f "$run/out/solar_face_late10_48_${RECONSTRUCT}_${SLURM_JOB_ID}.hst"
printf 'validated=yes\n' >> "$run/result.txt"
