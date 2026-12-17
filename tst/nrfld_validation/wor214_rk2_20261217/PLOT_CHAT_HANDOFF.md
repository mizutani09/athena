# 論文図作成チャットへの共有文（WOR-214 RK2再実行）

以下をそのまま貼り付けられます。

---

Radiative MHD waveの周期境界・純固有mode試験を、既存VL2と入力の積分器指定だけを変え、RK2で全23件再実行しました。対象はNarechania et al. (2025)のweak/strong × fast/slowを各N=64/128/256/512、weak Alfvénも各N、さらにstrong fastの固定N時間刻み対照2件と振幅対照1件です。XD上で全件正常終了し、raw HDF・input・logを回収、SHAも確認しました。結果と方法は `file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_rk2_20261217/tst/nrfld_validation/wor214_rk2_20261217/RK2_RESULTS.md`、VL2/RK2をrun単位で照合した全23件の図用CSVは `file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_rk2_20261217/tst/nrfld_validation/wor214_rk2_20261217/rk2_vl2_comparison.csv` です。

論文候補の第1図は4種magnetosonic modeの減衰率超過 `100(Γ_num/Γ_theory−1)` [%] とNの関係です。RK2でも各modeで約N⁻¹の傾きが続き、例えばstrong fastはN64で7.8118%、N512で0.9110%（VL2は7.7081%、0.9096%）でした。VL2とRK2は高Nでほぼ重なるため、両者を描く場合はマーカー・線種を分けてください。固定Nでdtを減らすとRK2の誤差はN64で7.8118→4.6432%、N512で0.9110→0.4404%になりました。これはCFL一定のN系列に含まれる時間誤差が約N⁻¹の傾きに強く寄与することを示します。図のN⁻¹線は観測傾きのガイドで、空間精度の証明ではありません。

第2図のAlfvén対照には、1周期後の複素Fourier係数誤差 `|â_num(T)/â_num(0)−exp(−iω_A T)|` を推奨します。RK2はN64で4.530e-3、N512で7.629e-5、観測傾きは約N⁻¹·⁹⁶です。Alfvénの理論的な輻射減衰はゼロなので「減衰率の相対誤差」は使えません。振幅偏差だけを見ると約N⁻³·⁰⁵ですが、計算全体の3次精度を意味しません。位相偏差は約N⁻¹·⁹²です。複素誤差なら振幅と位相の双方を含み、誤解が少ないと思います。

診断図PDFは `file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_rk2_20261217/tst/nrfld_validation/wor214_rk2_20261217/rk2_vl2_magnetosonic_damping.pdf`、`file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_rk2_20261217/tst/nrfld_validation/wor214_rk2_20261217/rk2_vl2_alfven_errors.pdf`、`file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_rk2_20261217/tst/nrfld_validation/wor214_rk2_20261217/rk2_vl2_fixed_n_timestep.pdf`。編集元は同じディレクトリの `make_comparison_figures.py` です。各runのFourier時系列とraw HDFは `file://wsl.localhost/Ubuntu/home/kosuke/simulation/wor214_rk2_runs_20261217/` にあります。既存VL2論文図の編集元・理論解・HTMLは `file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_rk2_20261217/tst/nrfld_validation/wor214_narechania_20261211/` を参照してください。今回の比較図は診断用で、論文既存図とTeXは未変更です。

解釈上、陽的RK2/VL2のどちらでも、全stage後に共通の全dt陰的FLD更新を1回行います。したがって積分器変更だけでmagnetosonicの約N⁻¹誤差が消えないことは、共通の陰的更新・分割に起因する時間誤差と整合します。ただし固定Nのdt対照だけで全誤差を一意に分解したわけではありません。原論文の境界駆動による空間減衰（複素k）と、この周期境界試験の時間減衰（実k、複素ω）も区別してください。

---

## 再生成と来歴

branchは `codex/wor214-rk2-20261217`。集計と図の再生成は、このworktreeで以下を実行します。

```bash
python3 tst/nrfld_validation/wor214_rk2_20261217/analyze_rk2.py
python3 tst/nrfld_validation/wor214_rk2_20261217/compare_integrators.py
python3 tst/nrfld_validation/wor214_rk2_20261217/make_comparison_figures.py
```

固定solver commitは `54494e9ee31c8abf87e2a7b9429748516383dd5d`、binary SHA256は `406d35c718a952a4300e3d5f38a24645a9bb59947397e45ea0`。`run_manifest.json`にrun別のSHA、XDのjob ID、実行場所を記録しています。`wave_summary.csv`には理論値・測定値・保存性・solver診断があります。
