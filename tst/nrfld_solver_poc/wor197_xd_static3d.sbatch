#!/usr/bin/env bash
#SBATCH --job-name=wor199_lis_static3d
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/work/mizutaniks/wor199-lis-20261130/logs/%x_%j.log
set -euo pipefail
source /etc/profile.d/modules.sh
source /work/opt/local/bin/enable-oneapi.sh
module load hdf5-parallel/1.14.5
export PATH="${I_MPI_ROOT}/bin:${PATH}"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export OMP_NUM_THREADS=1
for var in CPATH LIBRARY_PATH LD_LIBRARY_PATH; do
  IFS=: read -r -a entries <<< "${!var:-}"
  filtered=()
  for entry in "${entries[@]}"; do
    case "$entry" in
      /work/opt/local/miniconda3/py312_24.9.2/*) ;;
      *) filtered+=("$entry") ;;
    esac
  done
  export "$var=$(IFS=:; printf '%s' "${filtered[*]}")"
done
root=/work/mizutaniks/wor199-lis-20261130
cd "$root"
sha256sum -c incoming/checksums.sha256
mkdir -p source lis-source lis-install run-native run-lis
if [ ! -f source/configure.py ]; then tar -xzf incoming/wor199-xd-source-b99aa1a5f.tar.gz -C source; fi
if [ ! -f lis-source/lis-2.1.26/configure ]; then tar -xzf incoming/wor196-lis-2.1.26.tar.gz -C lis-source; fi
cd lis-source/lis-2.1.26
./configure --enable-mpi --disable-shared --prefix="$root/lis-install" CC=mpicc CXX=mpicxx > "$root/logs/lis-configure.log" 2>&1
make -j8 > "$root/logs/lis-make.log" 2>&1
make install > "$root/logs/lis-install.log" 2>&1
cd "$root/source"
python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx > "$root/logs/native-configure.log" 2>&1
make clean > "$root/logs/native-clean.log" 2>&1
make -j8 > "$root/logs/native-make.log" 2>&1
cp bin/athena "$root/native-athena"
python3 configure.py --prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -h5double -mpi --ccmd=mpicxx --include="$root/lis-install/include" --lib_path="$root/lis-install/lib" --lib=lis '--cflag=-DNRFLD_LIS_MPI -DMPICH_SKIP_MPICXX' > "$root/logs/lis-athena-configure.log" 2>&1
make clean > "$root/logs/lis-athena-clean.log" 2>&1
make -j8 > "$root/logs/lis-athena-make.log" 2>&1
cp bin/athena "$root/lis-athena"
sha256sum "$root/native-athena" "$root/lis-athena" "$root/incoming/wor199-verify-amr-input"
common=(mesh/nx2=16 mesh/nx3=16 mesh/x2max=0.5 mesh/x3max=0.5 refinement1/x2max=0.5 refinement1/x3max=0.5 problem/transverse_amplitude=0.02 time/nlim=4 output2/dcycle=1)
mpirun -np 8 "$root/native-athena" -i "$root/incoming/wor199-verify-amr-input" -d "$root/run-native" "${common[@]}" nrfld/linear_solver=fgmres > "$root/logs/native-run.log" 2>&1
mpirun -np 8 "$root/lis-athena" -i "$root/incoming/wor199-verify-amr-input" -d "$root/run-lis" "${common[@]}" nrfld/linear_solver=lis_user nrfld/lis_method=fgmres nrfld/lis_preconditioner=mg_vcycle nrfld/lis_allow_static_amr=true > "$root/logs/lis-run.log" 2>&1
printf 'COMPLETED static3d 8rank\n'
