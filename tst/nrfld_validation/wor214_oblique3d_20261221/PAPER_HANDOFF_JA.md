# 論文図作成チャット向け共有文（WOR-214 3D斜めRMHD波）

WOR-214のNarechania et al. (2025)周期固有mode試験を、波数
`k = 2π(1,2,3)/√14` の真の3D斜め伝播へ拡張した。長方形周期箱
`L=(√14,√14/2,√14/3)`、格子 `(N1,N1/2,N1/3)`、
`N1=48,96,192,384`。実効波長解像度は `Nλ=N1/√14`。背景磁場と波数の
角度は45°。strong/weak radiationのfast・slowの4条件と、輻射による
物理減衰が0のAlfvén対照をすべてN1=384まで完走した。

標準CFL=0.2のN1=384の減衰率相対誤差は、strong fast 4.63%、strong slow
3.81%、weak fast 6.10%、weak slow 6.80%。各位相周波数相対誤差は0.06%以下。
固定格子N1=192でCFL=0.2,0.1,0.05を使って減衰率から測った時間次数は
4条件で0.996–1.011。固定CFLの減衰率誤差は時間1次と空間誤差が混ざる。
最優先のstrong fastはN1=384、CFL=0.05でも完走し、減衰率相対誤差1.23%。
CFL=0.2と0.05の2点から時間外挿すると減衰率誤差0.0928%、位相周波数
誤差0.0155%。N1=192→384の外挿後の傾きは減衰率約2.44次、位相約1.83次。
N1=384の時間外挿は2点なので、その格子単独で時間次数を実測していない。
Alfvénの1周期後の振幅偏差は高解像度側で約3.05次、位相誤差は約1.92次。
初期複素固有modeの不要mode混入は4条件ともN1=192→384で約1/4となり、
3Dの面磁場・セル平均初期化の2次収束を確認した。減衰率の時間外挿後の
空間残差は粗い格子を含め約2.6–3.1次に見えるが、これは離散化全体の
形式精度を3次と主張する根拠ではない。

N1=192、CFL=0.05の一部はdebugの時間制限を超える見込みで中止し、同じ
入力をtestキューで完走した。Athena++がHSTへ追記した中止runの行は
解析時に除外した。`summary.csv`の`prior_history_rows`にその行数を記録。

論文の主図候補は `paper_candidate_3d_convergence.pdf`。左に4条件の
物理減衰率誤差、右にAlfvén位相誤差を置く。時間次数の根拠は
`figure_7_time_space_orders.pdf`、補助に3D断面
`figure_1b_3d_slices.pdf`と初期mode純度`figure_8_mode_purity.pdf`。
各図のPDF/PNG/SVGは同じ`results/`にある。作図styleは既存WOR-214の
`make_paper_figures.py`に合わせた。初期波形は空間分布図で固定表示。

作図script: `make_figures.py`。HTML生成: `make_report.py`。
`results/summary.csv`、`results/mode_purity.csv`、
`results/time_extrapolated.csv`、`results/compact_analysis_data.tar.gz`
から図を再生成できる。raw HDF/HST/logと各runのSHA manifestはXDの
`/work/mizutaniks/wor214_oblique3d_20261221/runs/` に保管。
production solver、default、論文TeXは変更していない。

自己完結した日本語HTML:
file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_oblique3d_20261221/tst/nrfld_validation/wor214_oblique3d_20261221/results/WOR214_3D_oblique_RMHD_wave_report.html

論文主図候補のPDF:
file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_oblique3d_20261221/tst/nrfld_validation/wor214_oblique3d_20261221/results/paper_candidate_3d_convergence.pdf

時間・空間誤差の分離図PDF:
file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_oblique3d_20261221/tst/nrfld_validation/wor214_oblique3d_20261221/results/figure_7_time_space_orders.pdf

図・CSV・作図scriptのフォルダ:
file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_oblique3d_20261221/tst/nrfld_validation/wor214_oblique3d_20261221/

この共有文はN1=384 strong fast CFL=0.05まで反映済み。
