# 論文担当チャットへの引き継ぎ（WOR-214）

## そのまま共有する短文

Radiative MHD wave（Narechania et al. 2025 に基づく周期境界・時間減衰検証）の論文図は、`/home/kosuke/simulation/athena_wor214_narechania_20261211` の branch `codex/wor214-narechania-damping-20261211` を参照してください。資料は `tst/nrfld_validation/wor214_narechania_20261211/` にあります。図の元データは `wave_summary.csv`（理論値・測定値・保存性など）、`table23_reproduction.csv`（文献Table 2–3の固有値再現）、各runの `fourier_timeseries.csv`（時系列）です。raw HDF・input・log・`setup.json` は別ディレクトリ `/home/kosuke/simulation/wor214_narechania_runs_20261211/` にあります。論文候補図は `paper_wave_verification.pdf/.svg/.png`、Alfvén対照は `paper_wave_alfven_control.*`、固定Nのdt対照は `paper_wave_timestep_control.*`。編集・再生成は `make_paper_figures.py`、日本語報告書とFigure 1–6は `make_report.py`、空間分布動画は `make_profile_videos.py` です。物理・数値設定と制約は `WOR214_Narechania_RMHD_wave_report.html` を参照してください。既存計算を使うだけならsolverの再実行は不要です。

## ファイルの対応

| 用途 | 参照先 |
| --- | --- |
| 論文用の3面図：強輻射fastの減衰、4 modeの減衰率・位相速度の収束 | `paper_wave_verification.pdf/.svg/.png`、生成元 `make_paper_figures.py` |
| 論文用の補助図：Alfvénの1周期後振幅・位相偏差 | `paper_wave_alfven_control.pdf/.svg/.png`、生成元 `make_paper_figures.py` |
| 論文用の補助図：固定Nでのdt感度 | `paper_wave_timestep_control.pdf/.svg/.png`、生成元 `make_paper_figures.py` |
| 報告書Figure 4など、空間分布静止図と日本語の説明 | `WOR214_Narechania_RMHD_wave_report.html`、生成元 `make_report.py` |
| 各modeの空間分布動画（N=128/512、初期profile固定） | `video_*_profiles.mp4`、生成元 `make_profile_videos.py` |
| theory・fit・誤差・保存性・Newton/FGMRES | `wave_summary.csv`、集計元 `analyze_runs.py` |
| 公表Tables 2–3の複素固有振動数との比較 | `table23_reproduction.csv`、理論元 `narechania_reference.py` |
| 各runのFourier振幅・位相、固有ベクトル、input、raw HDF、log | `/home/kosuke/simulation/wor214_narechania_runs_20261211/<case>_<mode>_n<N>_a<amplitude>_dt<cap>/` |
| runごとのsource・binary・PGen・input・raw dataのSHA、実行場所 | `run_manifest.json` |

標準の4条件（weak/strong × fast/slow）は各N=64/128/256/512、Alfvénも各N=64/128/256/512が保存されています。振幅・時間刻み対照は同じraw dataディレクトリ内で別runです。`make_paper_figures.py` は標準系列を `DT={64:0.002,128:0.001,256:0.0005,512:0.00025}` で選択します。

## 図だけ再生成する場合

```bash
cd /home/kosuke/simulation/athena_wor214_narechania_20261211
python3 tst/nrfld_validation/wor214_narechania_20261211/make_paper_figures.py
```

日本語HTMLにも変更した論文図を埋め込む場合は、続けて `python3 tst/nrfld_validation/wor214_narechania_20261211/make_report.py` を実行してください。`make_report.py` は報告書内の静止図も再生成します。動画の再生成は通常不要で、必要な場合だけ `make_profile_videos.py`（N=128）および `make_profile_videos.py --nx 512` を実行します。動画には `ffmpeg` が必要です。

## 図の解釈に必要な点

- 周期箱で実数kを固定し、複素ωの時間減衰を測定しています。原論文の境界駆動・複素kによる空間減衰とは測定量が異なります。
- `wave_summary.csv` の `gamma_*_s` は物理減衰率、`gamma_relative_error` は理論値に対する数値解の超過分です。Figure 4および論文候補図の減衰率誤差は数値拡散の診断です。
- 位相速度の符号付き誤差はCSVにあります。プロットは絶対値で、強輻射slow・N=512では符号が負です。
- N系列ではCFLに伴い実際のdtも変わります。図中のN⁻¹・N⁻²・N⁻³線は傾きのガイドで、純粋な空間精度の証明ではありません。固定Nでのdt対照は `paper_wave_timestep_control.*` を参照してください。
- 減衰率N⁻¹とAlfvén振幅N⁻³・位相N⁻²の由来、論文用Alfvén図の選択理由は `ERROR_ORDER_EXPLANATION.md` にまとめました。既存データから数値を再計算するには `error_order_model.py` を使います。
- raw dataディレクトリはgit管理外（約1.9 GB）です。SHAと実行履歴は `run_manifest.json`、XD高解像度runの詳細は `xd_hires_20261212/README.md` にあります。Production solver固定commitは `54494e9ee31c8abf87e2a7b9429748516383dd5d` です。
