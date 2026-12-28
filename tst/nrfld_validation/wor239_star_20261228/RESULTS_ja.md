# WOR-239 検証結果（2026-12-28）

## 対象と結論

**2026-12-28 追試による判定更新:** 非線形で亜音速・衝撃波形成前の単純波を解析的セル平均と直接比較した結果、Aは256セルで`E_r`誤差がB/Cの約10.4倍、512セルで圧力floorに達した。B/Cは512セルまでほぼ2次収束。**この固定λモデルではAよりB/Cが明確に適切で、正確な物質軌道関係と正値性からCを次の主要候補とする。** 詳細、条件、適用限界は `NONLINEAR_WAVE_ja.md`。以下の「Aを維持」はこの追試前の暫定判断であり、現在の推奨ではない。標準実装と既定値は変更していない。

**2026-12-29 追加:** 正値検査・fallback込みの全計算費用、可変λの衝撃波管と強い熱結合下のNewton失敗原因を `COST_VARIABLE_LAMBDA_ja.md` に整理した。可変λ下の頑健性は確認できたが、精度順位はまだ決められない。

**追記:** 星の大きな密度差についての追加試験は `DENSITY_CONTRAST_ja.md` を参照。密度・圧力・Erが同時に大きく変わる比1000の試験では、同一1ステップ後の局所ErにA対B/Cで約5.6%の差が出た。したがって「小規模音波で差がない」ことを星へ外挿してはいけない。採否には実際の星の静水圧層での平衡保持と参照解が必要。

固定ソース `54494e9ee31c8abf87e2a7b9429748516383dd5d` から独立ブランチ `codex/wor239-star-20261228` を作った。Aは既存の接触波風上 `E_r`、BはHLLC/HLLD star密度比の一次補正、Cはその冪乗補正。`fld/radiation_star_state` の既定はA。波速、CFL、ガス/MHD star構築、再構成、λ/ζ、陰的FLDは固定した。B/Cの超音速面だけ原状態の速度を使う。`fld/radiation_star_diagnostics=true` で各ブロックの試行とfallbackを記録する。

**追試前の暫定判断:** 小振幅の線形音波ではB/Cの精度改善は見えなかった。非線形単純波の追試でこの判断は覆った。輻射衝撃波管には真の高解像度参照解がなく、その優劣はなお未確定。Bは強膨張で局所状態が負になりfallbackを要する。Cは正値でも `pow` の追加費用がある。完全な輻射MHDリーマン解、衝撃波の厳密RH条件をB/Cが満たすという主張はできない。

## 比較の要点（倍精度計算・倍精度HDF）

| 試験 | A | B | C | 解釈 |
|---|---:|---:|---:|---|
| 固定λ音波、64セル、速度L1誤差 | 1.23741158e-8 | 1.23741175e-8 | 1.23741175e-8 | どれも32/64/128でほぼ2次収束。B/Cの改善なし |
| 同、輻射エネルギーL1誤差 | 3.16788921e-9 | 3.16789366e-9 | 3.16789366e-9 | 差は極めて小さい |
| 平衡、16×16×4、最終最大速度 | 1.00697e-16 | 1.00400e-16 | 1.00400e-16 | 15サイクルで機械精度の静止 |
| 輻射衝撃波管128セル、最小ρ | 0.755250 | 0.755491 | 0.755482 | 全ケース正値。真値なし |
| 同、最終最大|v| | 1.648229 | 1.646615 | 1.646662 | 差は約0.1%、方向だけで優劣は決められない |
| 同、`E_r` L1差対A | — | 1.51981e-4 | 1.46755e-4 | 解像度増で差が縮む傾向 |
| 強膨張、B/C star試行 | — | 52,224 | 52,224 | 各モードの全ブロック合計 |
| 同、負のstar候補→A fallback | — | 1,024 | 0 | Bの正値限界を実流で確認 |
| 非ゼロB・強輻射/厚い場、最小ガス圧 | 319.201 | 319.299 | 319.298 | 16³、10ステップ、全ケース正値 |

固定ソースを別worktreeで同じ設定・64セル衝撃波管に再ビルドし、Aの最終 `prim` と `user_out_var` の全値がビット一致した。磁場を厳密にゼロにしたHLLD-FLDは、HLLC-FLDとA/B/Cそれぞれ全14 HDF変数がビット一致した。

Mach 2/5 の64×4×4短時間パイロット（それぞれ t=2e-4、102/61サイクル）は全モードでρ・p・Er正、Newton最大2/3回、B/C fallback 0。これは本来の最終時刻0.05/0.04よりかなり短く、発達した放射衝撃波の検証ではない。Mach 2の2レベルAMRでは最終17ブロック（level 0:15、level 1:2）、全モード正値・fallback 0。Bの1/2 MPIランク比較ではρ、p、主速度がビット一致し、Er最大差1.69e-21（最大Erの1.21e-16）。横速度の差は絶対値4.30e-17以下。

周期境界の32×4×4輻射パルスでは質量相対誤差 |δM/M|≤2.0e-16、ガス+輻射全エネルギー相対誤差はHDF集計で0。非ゼロB、厚い固定に近い場の16³試験では全モード |δM/M|≤2.0e-15、|δE_total/E_total|≤1.8e-15（HST集計）。固定境界の衝撃波管で境界流束を差し引かずに全領域エネルギー差を「保存誤差」とは呼ばない。面での合成エネルギー流束の相殺条件と、ζ≠1+λの場合の残差は `THEORY_ja.md` を参照。

## 費用

同一ローカルCPUの `mpicxx -O3`、連続8百万面×7反復の式単体中央値: A 0.381 ns/面、B 1.270 ns/面、C 8.588 ns/面。この測定は算術式のみで、HLLC全体・FLD全体の費用を表さない。64セル音波のMPI 2ランク全計算を各7回、順序を入れ替えて測ると、CPU秒/サイクル中央値は A 1.011e-3、B 1.054e-3、C 1.091e-3。Aの範囲0.994–1.203e-3、B 1.013–1.115e-3、C 1.052–1.103e-3で重なりがある。全計算の増分は小さく、測定ノイズを含むため精密な速度比とはしない。陰解法の反復数は各試験で同等だった。

## 再現

基準ソースとの差分はこのブランチのcommitを参照。全実行は同じ問題・ソルバー内のA/B/Cを一つのバイナリから切替える。例:

```sh
python3 configure.py --prob=nrfld_shock_tube --eos=adiabatic -nrmgfld -hdf5 -h5double -mpi --flux=hllc
make -j8
WOR239_NX1=128 bash tst/nrfld_validation/wor239_star_20261228/run_shock_small.sh tst/nrfld_validation/wor239_star_20261228/shock_n128_runs
python3 tst/nrfld_validation/wor239_star_20261228/analyze_shock.py
```

`run_acoustic.sh` には `--prob=nrfld_sound ... --flux=hllc`、`run_static_short.sh` と `run_pulse_small.sh` には `--prob=nrfld_advect_radiation_pulse ... --flux=hllc`、`run_mhd_smooth.sh` には `--prob=nrfld_lis_performance_ideal ... -b --flux=hlld_fld`、`run_mach_shock_pilot.sh` には `--prob=nrfld_radiative_shock ... --flux=hllc` で同じ `-nrmgfld -hdf5 -h5double -mpi --eos=adiabatic` を付ける。各スクリプトは原入力をコピーして切替キーを追加し、原入力やmainは変更しない。

出力: `acoustic_errors.csv` / `acoustic_n64.png`、`shock_metrics.csv` / `shock_differences.csv` / `shock_n64_profiles.png`、`static_metrics.csv`、`pulse_metrics.csv` / `pulse_pairwise.csv`、`robustness_metrics.csv`、`bench_star.csv` / `bench_total.csv`。入力と実行ログは `logs.tar.gz` に同梱し、非圧縮の各run directoryも手元に残す。`THEORY_ja.md` に導出、CASTROとの相違、追加手法と出典を記載。

未確定事項: 面単位の全ケースでのガス内部エネルギー許容領域、高解像度の発達したMach 2/5衝撃波、変λの精度参照解、広範なAMR階層での定量的収支、全HLLC/HLLDソルバー単体の費用は未検証。固定λの非線形単純波ではB/Cの明確な精度改善を示した。既定値採用の主張には可変λ・衝撃波などの追加評価が必要。
