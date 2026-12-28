# WOR-239：静的ガス圧・輻射圧平衡のB/C比較

既存の`athinput.nrfld_static_equilibrium`と`nrfld_advect_radiation_pulse`の`static_equilibrium_2d`を使った。64×64×4、CFL 0.03、周期境界、HLLC-FLD、2ランク。物理的輻射力、mixed-frame仕事・輸送を有効にした。密度依存不透明度`opacity_mass_coeff × rho`を使用し、`fixed_flux_limiter=true`、λ=1/3。初期全圧の相対空間変動は約`2.76e-16`。固定ソース由来の独立worktree`codex/wor239-static-stress-20261229`で同一バイナリをB/Cに使用した。元入力の`nr_threshold=0`だと時刻0・`dt=0`の準備段階で厳密なゼロ判定からNewton `backtracking_exhausted`となるため、診断入力では`nr_threshold=threshold=1e-10`へ設定した。この設定でB/Cの物理的更新を同じ条件で比較できる。

| 物理時刻 | ステップ | B/C最大速度 (cm/s) | B/C最大Mach | 全圧相対範囲 | B/C最終状態 |
|---:|---:|---:|---:|---:|---|
| `1e-7 s` | 13 | `2.49e-9` / `2.49e-9` | `9.72e-17` / `9.72e-17` | `6.29e-16` | ビット一致 |
| `1e-6 s` | 122 | `1.12e-8` / `1.12e-8` | `4.49e-16` / `4.49e-16` | `6.29e-16` | ビット一致 |
| `1e-4 s` | 12,168 | `5.908877475868745e-8` / 同値 | `2.367373141413774e-15` / 同値 | `6.29e-16` | 全変数ビット一致 |

最終時刻のRMS速度は両者`1.186037477311331e-8 cm/s`。ρ、Erは全セルで初期値とビット一致し、質量・全エネルギーの初期値からの集計差は0。Newton反復の最大値は0で、線形ソルバーの呼び出しはない。静止解では面速度と星密度比の変化がほぼゼロで、B/Cの局所補正式は同じ値になる。そのためこの試験はCによる平衡保持の悪化がないことを確認するが、BとCの精度順位を判定しない。数値は`static_bc_metrics.csv`、速度の時間発展は`static_bc_full_velocity.png`、再現は`run_static_bc.sh`、解析は`analyze_static_bc.py`。入力・ログ・初期/最終HDF5・historyは`static_bc_archive.tar.gz`に収めた。
