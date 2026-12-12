# WOR-214: Narechania et al. radiative MHD waves

論文図の担当者に渡すファイル一覧と再生成方法は `PAPER_FIGURE_HANDOFF.md` にまとめました。

議論用の主成果は `WOR214_Narechania_RMHD_wave_report.html`（Figure 1–7、N=128/512の空間分布動画計10本、論文候補図を埋め込んだ単一HTML）です。静止図は個別のPNG/PDF、論文候補図はSVGも保存しています。動画はMP4も保存しています。前回のWOR-214報告書と論文TeXは変更していません。

## 再生成

```bash
cd /home/kosuke/simulation/athena_wor214_narechania_20261211
python3 tst/nrfld_validation/wor214_narechania_20261211/narechania_reference.py
python3 tst/nrfld_validation/wor214_narechania_20261211/analyze_runs.py
python3 tst/nrfld_validation/wor214_narechania_20261211/make_profile_videos.py
python3 tst/nrfld_validation/wor214_narechania_20261211/make_profile_videos.py --nx 512
python3 tst/nrfld_validation/wor214_narechania_20261211/make_paper_figures.py
python3 tst/nrfld_validation/wor214_narechania_20261211/make_report.py
```

動画生成には `ffmpeg` が必要です。N=128/512の保存済みraw HDFを順に使用し、初期波形と縦軸範囲を全フレームで固定します。各時刻の線形理論と数値解を重ね、最後の保存時刻を1秒保持します。動画生成時に新たなsolver計算は行いません。高解像度runは `xd_hires_20261212/README.md` に投入条件・失敗したpilot・SHAを記録しています。

`prepare_run.py` はケース別のinputと係数を生成します。実行例:

```bash
python3 tst/nrfld_validation/wor214_narechania_20261211/prepare_run.py strong fast 64 --periods 1 --dt-cap .002 --output-dt .025
cd /home/kosuke/simulation/wor214_narechania_runs_20261211/strong_fast_n64_a1e-05_dt0.002
/home/kosuke/simulation/athena_wor214_narechania_20261211/bin/athena -i input > run.log 2>&1
```

ビルド設定は `python3 configure.py --prob=nrfld_narechania_wave --coord=cartesian --eos=adiabatic --flux=hlld_fld -b -nrmgfld -mpi -hdf5 -h5double`、続いて `make -j8`。production solver自体は固定しています。Alfvénの横偏波を初期化するため、main run完了後に検証PGenだけを拡張して再ビルドしました。

新規raw HDF、入力、ログ、mode別Fourier時系列: `/home/kosuke/simulation/wor214_narechania_runs_20261211/`。runごとのbinary/PGen/input SHAと初期・最終raw HDF SHAは `run_manifest.json`。main runとAlfvén runはPGenバージョンが異なります。main runの初期PGenソースは `nrfld_narechania_wave_initial.cpp` に保存し、そのbinaryを同一configure条件で再ビルドしてSHAを記録しました。全runでproduction solverは固定commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`、src tree `62db17d416cd7f2e733b134d95f939a7c33746cf` に対応します。

原論文は境界駆動・空間減衰、本計算は周期境界・時間減衰です。複素ωと複素kを混同せず、原論文Figures 11–16への直接重ね合わせは行っていません。初回系列ではsolverの失敗runはありません。実行途中のN256ログを解析しようとして集計scriptが停止したため、完了runのみ対象とするguardを追加しました。N=512を含め、1周期あたり約30–101時刻を保存しています。

`wave_summary.csv` には、実数kを固定した複素ωから求めた理論・測定位相速度 `phase_speed_*_cm_s`、物理減衰率 `gamma_*_s`、固有ベクトル誤差、保存量、solver収束を分けて記録しています。2026-12-12追補では、既存の強輻射fast N=256を再利用し、残るN=256と全条件N=512をXDで新規実行しました。N=512固定の強輻射fast dt対照も別に実行し、空間と時間の誤差を区別します。

Figure 4の収束誤差は両対数表示です。位相速度誤差は強輻射slow N=512のみ符号が負になるため、図では絶対値を表示し、符号付き値はHTMLの表とCSVに残しています。Figure 6とAlfvén論文補助図は、1周期後の `|A(T)/A(0)-1|` と `|φ_num(T)-φ_ref(T)|/(2π)` をNに対して両対数表示します。`N^-3`/`N^-2` は傾きのガイドであり、CFLによるdtの変化も含む系列から純粋な空間精度を主張するものではありません。
