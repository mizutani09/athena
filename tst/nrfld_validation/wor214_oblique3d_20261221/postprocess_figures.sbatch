#!/usr/bin/env bash
#SBATCH --account=a
#SBATCH --partition=M-test-a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=wor214_obl3d_figures
#SBATCH --output=/work/mizutaniks/wor214_oblique3d_20261221/figures_%j.out
set -euo pipefail
root=/work/mizutaniks/wor214_oblique3d_20261221
cd "$root"
python3 analyze.py runs >analyze_figures.log 2>&1
python3 make_figures_extended.py --root runs --out results_extended >figures_extended.log 2>&1
cp runs/summary.csv results_extended/
if [[ -s runs/mode_purity.csv ]]; then cp runs/mode_purity.csv results_extended/; fi
if [[ -s extended_compact.tgz ]]; then
  cp extended_compact.tgz results_extended/compact_analysis_data.tar.gz
fi
python3 make_report_extended.py --root runs --out results_extended >report_extended.log 2>&1
sha256sum make_figures_extended.py make_report_extended.py \
  results_extended/summary.csv results_extended/time_extrapolated.csv \
  results_extended/WOR214_3D_oblique_RMHD_wave_report.html \
  >results_extended/provenance.sha256
if [[ -s results_extended/compact_analysis_data.tar.gz ]]; then
  sha256sum results_extended/compact_analysis_data.tar.gz >>results_extended/provenance.sha256
fi
date -Ins >results_extended/figures_complete.txt
