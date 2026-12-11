# WOR-214 議論用資料

`WOR214_radiative_mhd_wave_report.html` は、Figure A–H を埋め込んだ自己完結HTMLです。図のPNG/PDFは個別にも保存しています。生成スクリプトは `make_report.py`、数値診断は `analysis_metrics.json` です。

再生成:

```bash
cd /home/kosuke/simulation/athena_wor214_explainer_20261211
python3 tst/nrfld_validation/wor214_explainer_20261211/analyze_additional.py
python3 tst/nrfld_validation/wor214_explainer_20261211/make_report.py
```

既存raw data: `/home/kosuke/simulation/wor213_runs_20261209/wave_final_v2/`。既存の実行command、binary/input/PGen SHA、source commit/treeは `../wor213_review_20261209/magnetosonic_run_manifest.json`。追加raw data: `/home/kosuke/simulation/wor214_runs_20261211/`。追加5 runのcommand、raw SHAと集計は `additional_run_manifest.json`、`additional_runs.csv`。binary/input/PGen SHAは既存実行と一致。依存: numpy, scipy, matplotlib, h5py。

既存のN=16/32/64はdtも同時に変化するため、空間次数と時間次数を分離していません。追加でN64のdt感度3点とN128の2点を取得しました。N64の位相誤差には空間・時間誤差の相殺が見えるため、全体の次数fitは行っていません。保存時刻は0、1/4周期、1周期のみです。Figure Cは理論上の係数掃引で、各点に対応する数値実行はありません。論文TeXと採用Figureは変更していません。
