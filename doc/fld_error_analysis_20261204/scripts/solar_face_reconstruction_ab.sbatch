#!/usr/bin/env bash
# Same-post-remap-restart A/B of the upper half-cell opacity reconstruction.
# Each 96/48 km pair starts from the exact same conserved restart per grid.
# Only problem/reconstruct_top_face_opacity changes within a pair.
#SBATCH --job-name=fld_face_opac
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor91/fld_error_audit_20261204/solar_face_reconstruct_%j.out

set -euo pipefail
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

for resolution in 96 48; do
  seed="$audit/solar_face_${resolution}_355918/out/solar_face_${resolution}_355918.final.rst"
  for mode in on off; do
    run="$audit/solar_face_opacity_${resolution}_${mode}_${SLURM_JOB_ID}"
    mkdir -p "$run/out"
    export FLD_AUDIT_FACE_DUMP_PREFIX="$run/face"
    sha256sum "$binary" "$input" "$seed" "$eos" "$opacity" > "$run/inputs.sha256"
    if [[ $mode == on ]]; then reconstruct=true; else reconstruct=false; fi
    cd "$root"
    set +e
    srun --mpi=pmi2 --ntasks=12 --cpu-bind=cores \
      "$binary" -r "$seed" -i "$input" -d "$run/out" -t 00:03:00 \
      "job/problem_id=solar_face_opacity_${resolution}_${mode}_${SLURM_JOB_ID}" \
      "hydro/eos_file_name=$eos" \
      problem/bottom_bc_mode=rempel_hd2 problem/bottom_heating_cgs=0 \
      problem/PBND=235.97589 problem/s_in_from_profile=false problem/s_in=1.6625e9 \
      "problem/reconstruct_top_face_opacity=$reconstruct" problem/rad_top_alpha=0.56 \
      problem/refine_all_one_level=false nrfld/nr_threshold=5e-6 \
      output2/dt=100000 output2/next_time=100000 \
      output3/dt=100000 output3/next_time=100000 \
      output4/dt=100000 output4/next_time=100000 \
      output5/dt=100000 output5/next_time=100000 \
      output6/dt=100000 output6/next_time=100000 \
      output7/dt=100000 output7/next_time=100000 \
      time/tlim=90000.10 time/nlim=1362144 > "$run/run.log" 2>&1
    raw=$?
    set -e
    printf 'resolution=%s\nreconstruct=%s\nraw_srun_exit=%s\n' \
      "$resolution" "$reconstruct" "$raw" > "$run/result.txt"
    test "$raw" -eq 0
    test "$(find "$run" -maxdepth 1 -name 'face_*_call0.csv' | wc -l)" -gt 0
    grep -q '^Terminating on ' "$run/run.log"
    printf 'validated=yes\n' >> "$run/result.txt"
  done
done
