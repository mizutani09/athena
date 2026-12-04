#!/usr/bin/env bash
# Build the frozen publication-candidate src/ tree in an independent XD copy.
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
build="$audit/wor119_candidate_src"
mkdir -p "$build"
tar -xzf "$audit/wor119_candidate_source.tar.gz" -C "$build"
cd "$build"
python3 configure.py --prob=nrfld_shock_tube --eos=adiabatic -nrmgfld -mpi -hdf5 \
  > "$audit/wor119_candidate_configure.log" 2>&1
make -j12 > "$audit/wor119_candidate_build.log" 2>&1
sha256sum bin/athena src/defs.hpp "$audit/wor119_candidate_source.tar.gz" \
  > "$audit/wor119_candidate_build.sha256"
