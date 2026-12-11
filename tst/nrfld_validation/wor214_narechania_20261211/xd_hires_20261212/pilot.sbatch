#!/usr/bin/env bash
# Build the pinned NR-FLD source and run one N=256 wave on XD.
#SBATCH --account=a
#SBATCH --partition=P-debug
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor214_wave_pilot
#SBATCH --output=/work/mizutaniks/wor214_wave_hires_20261212/pilot_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles
module purge >/dev/null 2>&1
module load tbb/2021.11 compiler-rt/2024.0.2 oclfpga/2024.0.0
module load compiler/2024.0.2 mpi/2021.13 hdf5-parallel/1.14.5
export OMP_NUM_THREADS=1 I_MPI_HYDRA_BOOTSTRAP=slurm
root=/work/mizutaniks/wor214_wave_hires_20261212
source_dir=$root/source
run=$root/runs/weak_fast_n256_a1e-05_dt0.0005
mkdir -p "$source_dir" "$run"
cp "$0" "$run/job_script.sbatch"
module list 2> "$run/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm_job.txt"
tar -xzf "$root/source.tgz" -C "$source_dir"
cd "$source_dir"
python3 configure.py --prob=nrfld_narechania_wave --coord=cartesian \
  --eos=adiabatic --flux=hlld_fld -b -nrmgfld -mpi -hdf5 -h5double \
  > "$run/configure.log" 2>&1
make -j8 > "$run/build.log" 2>&1
sha256sum bin/athena > "$root/binary.sha256"
sha256sum src/pgen/nrfld_narechania_wave.cpp > "$root/pgen.sha256"
cp "$root/binary.sha256" "$run/binary.sha256"
cp "$root/pgen.sha256" "$run/pgen.sha256"
cd "$run"
sha256sum input setup.json > input_setup.sha256
/usr/bin/time -v -o resources.txt mpirun -np 8 "$source_dir/bin/athena" -i input \
  > run.log 2> run.err
grep -q 'Terminating on time limit' run.log
test -s narechania_wave.prim.00000.athdf
date -Ins > complete.txt
