#!/bin/bash
# Audit all saved HDF states in the WOR-124 second-core table gate. The
# analysis script later selects only rows matching the accepted trajectory.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor220_allpeaks
#SBATCH --output=/work/mizutaniks/wor213_collapse_peaks_all_20261209/job_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
root=/work/mizutaniks/wor213_collapse_peaks_all_20261209
base=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/secondcore_table_gate_20261207
binary=/work/mizutaniks/wor213_collapse_peaks_20261209/snapshot_peaks
test -x "$binary"
module list 2> "$root/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$root/slurm_job.txt"
find "$base" -maxdepth 4 -type f -name '*.prim.*.athdf' \
  | sort -u > "$root/all_snapshot_paths.txt"
test "$(wc -l < "$root/all_snapshot_paths.txt")" -ge 180
mapfile -t files < "$root/all_snapshot_paths.txt"
"$binary" "${files[@]}" > "$root/all_snapshot_peaks.csv" \
  2> "$root/reader_stderr.log"
test "$(wc -l < "$root/all_snapshot_peaks.csv")" -eq \
  "$(( ${#files[@]} + 1 ))"
date -Ins > "$root/complete.txt"
