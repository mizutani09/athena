#!/bin/bash
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor238_owner
#SBATCH --output=/work/mizutaniks/wor238_face_20261228/owner_%j.out

set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5 || true
wor238_intel_library_path=$(printf '%s' "$LD_LIBRARY_PATH" | tr ':' '\n' \
    | grep -v '/miniconda3/' | paste -sd: -)
export LD_LIBRARY_PATH="$wor238_intel_library_path"

root=/work/mizutaniks/wor238_face_20261228
repo=$root/source
evidence=$repo/tst/nrfld_validation/wor238_face_20261228
cd "$repo"
git rev-parse HEAD > "$root/owner_source_commit.txt"
git status --short > "$root/owner_source_status.txt"
python3 configure.py --prob=nrfld_advect_radiation_pulse --eos=adiabatic \
    -nrmgfld -mpi -hdf5 -h5double --nghost=3 --cxx=icpx --mpiccmd=mpiicpx \
    > "$root/owner_build_config.log"
make -j16 > "$root/owner_build.log" 2>&1
sha256sum bin/athena > "$root/owner_binary.sha256"
ldd bin/athena | grep -E 'libmpi|libhdf5' > "$root/owner_binary_libraries.txt"
grep -q '/oneapi/mpi/' "$root/owner_binary_libraries.txt"

for contrast in r3_short r100_short; do
  if [[ "$contrast" == r3_short ]]; then opacity=0.75;
  else opacity=0.0225; fi
  for spec in '64 16 4 A B D E_owner_ghost' \
              '64 32 2 E_owner_ghost' \
              '128 32 4 E_owner_ghost'; do
    read -r n block ranks methods <<< "$spec"
    for method in $methods; do
      run="$root/evolved_owner/${contrast}_n${n}_b${block}_${method}"
      mkdir -p "$run"
      srun --mpi=pmi2 --cpu-bind=cores -n "$ranks" "$repo/bin/athena" \
          -i "$evidence/athinput.wor238_full3d" -d "$run" \
          "job/problem_id=wor238_${contrast}_n${n}_b${block}_${method}" \
          time/nlim=200 time/tlim=0.0001 time/cfl_number=0.002 time/xorder=3 \
          "mesh/nx1=$n" "mesh/nx2=$((n/2))" "mesh/nx3=$((n/2))" \
          mesh/x1min=0 mesh/x1max=2 mesh/x2min=0 mesh/x2max=1 \
          mesh/x3min=0 mesh/x3max=1 \
          "meshblock/nx1=$block" "meshblock/nx2=$block" "meshblock/nx3=$block" \
          output1/dcycle=1 output2/dt=0.0001 output3/dt=0.0001 \
          problem/problem_type=wor238_trial problem/wor238_profile=oblique_gaussian \
          problem/wor238_center=0.4 problem/wor238_width=0.15 \
          problem/wor238_kx=1 problem/wor238_ky=1 \
          problem/wor238_amplitude=0.6 problem/v0=0 \
          "problem/opacity_mass_coeff=$opacity" \
          problem/force_lambda_one_third=false \
          nrfld/nr_threshold=1e-10 nrfld/threshold=1e-10 \
          fld/fixed_flux_limiter=false "fld/wor238_face_method=$method" \
          > "$run/run.log" 2>&1
      if grep -q 'FATAL ERROR\|Newton-Raphson solve failed' "$run/run.log"; then
        echo "Run failed: $run" >&2
        exit 1
      fi
      grep -E 'Terminating on|time=.*cycle=' "$run/run.log" | tail -2
    done
  done
done
date -Ins > "$root/owner_completed.txt"
