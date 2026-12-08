#!/bin/bash
# Read accepted saved WOR-124 snapshots; no new simulation is launched.
#SBATCH --account=a
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=wor220_peaks
#SBATCH --output=/work/mizutaniks/wor213_collapse_peaks_20261209/job_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge >/dev/null 2>&1
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0
module load PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
root=/work/mizutaniks/wor213_collapse_peaks_20261209
base=/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/secondcore_table_gate_20261207
src="$root/collapse_snapshot_peaks_hdf5.cpp"
binary="$root/snapshot_peaks"
module list 2> "$root/modules.log"
scontrol show job "$SLURM_JOB_ID" > "$root/slurm_job.txt"
mpiicpx -O2 -std=c++11 \
  -I/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/include \
  "$src" \
  -L/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/lib \
  -Wl,-rpath,/work/opt/local_oneapi/hdf5-parallel/1.14.5/INTEL/2024.0/lib \
  -lhdf5 -o "$binary"
sha256sum "$src" "$binary" > "$root/reader_sha256.txt"
: > "$root/accepted_snapshot_paths.txt"
for job in 358425 358432 358465 358468 358469 358477 358484 \
           358498_stage_1 358498_stage_2 358498_stage_3; do
  folder="$base/refine_job_${job}/output"
  test -d "$folder"
  find "$folder" -maxdepth 1 -type f -name '*.prim.*.athdf' -print \
    >> "$root/accepted_snapshot_paths.txt"
done
sort -u "$root/accepted_snapshot_paths.txt" \
  -o "$root/accepted_snapshot_paths.txt"
test "$(wc -l < "$root/accepted_snapshot_paths.txt")" -gt 10
while IFS= read -r file; do
  stat -c '%n %s %Y' "$file"
done < "$root/accepted_snapshot_paths.txt" > "$root/snapshot_file_sizes.txt"
mapfile -t files < "$root/accepted_snapshot_paths.txt"
"$binary" "${files[@]}" > "$root/accepted_snapshot_peaks.csv" \
  2> "$root/reader_stderr.log"
test "$(wc -l < "$root/accepted_snapshot_peaks.csv")" -eq \
  "$(( ${#files[@]} + 1 ))"
date -Ins > "$root/complete.txt"
