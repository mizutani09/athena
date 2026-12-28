# WOR-238: Dを既定の面閉包として採用

2026-12-28。独立ブランチ上で、Cartesian NR-FLDのHLLC面閉包の既定値をDにした。`fld/wor238_face_method`の明示指定がない場合、面の`E_f`、`σ_f`、法線・接線の全勾配から単一の`R_f`を求め、同じ`R_f`からλとζを計算して面の左右へ渡す。A/B/C/Eはこのブランチで過去の比較を再現する診断用選択肢として残す。試験入力もDに更新した。Dは現行ステンシルがCartesian用なので、他の座標でDを選んだ場合は起動時に明示的に停止する。

## 反復数の解釈

Dの面λ・ζは明示的HLLCの状態・流束に使う。暗黙Schur拡散行列の面係数をこのD値へ直接置き換える変更ではない。従って「係数分布がより正しいので線形反復数が増える」という因果関係は、今回の測定だけでは示せない。D/Bで明示的な更新状態と後続の暗黙問題の右辺が異なれば、反復数も変わり得る。最も薄い試験の最大線形反復はB=180、D=447（再始動幅50・上限500）だったが、正確さと反復数の単調な関係を表す数値ではない。既定FGMRES(20)の停止原因は [D_VS_B_AND_SOLVER_CAUSE_ja.md](D_VS_B_AND_SOLVER_CAUSE_ja.md) の通り、強い拡散支配と係数差の下での再始動停滞である。ソルバーの既定設定は変更していない。

この薄い試験の初回solveを係数診断付きでB/D比較した。最細MGレベルの面係数比はB=`5.43051385e5`、D=`5.43054052e5`（約5 ppm差）、拡散対角項の最大値は双方`2.62081904e6`、反応割合の最小値も双方`3.81561089e-7`。一方、初回FGMRES反復はB=140、D=180。**行列の集計値は非常に近い**が、右辺・行列の局所差や前処理誤差への感度はこの集計だけでは分離できない。反復増加を「Dの係数分布がより正しいため」と特定する根拠はない。再現は`run_stress_local.sh`に`WOR238_STRESS_ONLY=thin_face`, `WOR238_STRESS_COEFFICIENT_DIAGNOSTICS=true`, `WOR238_STRESS_RESTART=50`, `WOR238_STRESS_MAX_ITERATIONS=500`, `WOR238_STRESS_TLIM=0.0001`を指定する。

## 実装上の注意と検証

cell上のλ・ζ計算は維持した。これらは面値の一時再構成だけでなく、`AddMixedFrameSource`でも使われる。最初にこの計算を省く試行をしたところ、面出力は同一でも時間発展の解が変わったため取り消した。修正後の短時間・斜めGaussian試験は変更前Dと最終HDF5の全14変数が**配列要素まで完全一致**した。

`run_d_default_smoke.sh` は`wor238_face_method`行を削除した入力とD明示入力を、同じバイナリで2 MPI rank・8 MeshBlock・1 cycle実行する。全方向の面CSVとhistoryはバイト単位で一致し、ログは`[FLD_FACE_CLOSURE] method=D`、完走、輻射力・mixed-frame項有効を示した。既存の変更前Dの凍結面CSVとも全8ファイルが一致した。ビルドと本試験は成功。main・論文には変更を加えない。

採用理由は [D_LITERATURE_REVIEW_ja.md](D_LITERATURE_REVIEW_ja.md) および [D_VS_B_AND_SOLVER_CAUSE_ja.md](D_VS_B_AND_SOLVER_CAUSE_ja.md) の解析面精度と共通閉包である。不透明度の不連続に対する算術面平均、AMR粗密面、非Cartesian座標、長時間の強い衝撃波は未検証なので、その範囲への一般化はしない。
