#!/usr/bin/env bash
# Starts only if the M-test-a N512 strong-fast job exceeds its 30-minute limit.
#SBATCH --account=a
#SBATCH --partition=M-large-a
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --job-name=wor214_rescue
#SBATCH --output=/work/mizutaniks/wor214_wave_rk2_cfl2_20261217/rescue_%j.out
set -euo pipefail
root=/work/mizutaniks/wor214_wave_rk2_cfl2_20261217
export PILOT_CASE=strong_fast_n512_a1e-05_dt0.00025_cfl0.025
run=$root/runs/$PILOT_CASE
if [[ -f $run/complete.txt ]]; then
  echo 'Previous test job completed; rescue is unnecessary.'
  exit 0
fi
cd "$run"
for file in run.log run.err resources.txt; do
  if [[ -e $file ]]; then mv "$file" "failed_test_${file}"; fi
done
rm -f narechania_wave.*.athdf narechania_wave.*.athdf.xdmf narechania_wave.hst
rm -f initial_hdf.sha256 final_hdf.sha256 complete.txt
bash "$root/run.sbatch"
