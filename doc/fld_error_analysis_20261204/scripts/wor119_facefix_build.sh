#!/usr/bin/env bash
# On XD: copy the archived WOR-119 source, apply only the frozen face-state
# reconstruction patch, and rebuild with the same configured Makefile.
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

audit=/work/mizutaniks/wor91/fld_error_audit_20261204
source_dir="$audit/wor119_fld_src"
build_dir="$audit/wor119_facefix_src"
if [[ ! -d "$build_dir" ]]; then cp -a "$source_dir" "$build_dir"; fi
cd "$build_dir"
patch --forward -p1 < "$audit/wor119_face_state_patch.patch"
make -j12 > "$audit/wor119_facefix_build.log" 2>&1
sha256sum bin/athena src/fld/calculate_radiation_face_states.cpp \
  "$audit/wor119_face_state_patch.patch" > "$audit/wor119_facefix_build.sha256"
