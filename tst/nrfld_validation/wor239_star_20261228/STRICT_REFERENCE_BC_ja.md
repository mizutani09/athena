# WOR-239: 厳密参照解による B/C 比較（2026-12-29）

## 判定

**固定 `λ=f=1/3` の物質圧縮に伴う輻射エネルギーの有限変化としては C が正しく、B はその一次近似である。** 一方、実際の HLLC-FLD に入れた B/C を厳密な時間発展解と比較しても、今回の滑らかな単純波と密度比 25・10000 の希薄波では、**C が全変数・全解像度で小さい誤差を与えるという結果にはならない**。速度・密度・ガス圧・輻射エネルギーで順位が入れ替わる。したがって選択理由は「全 PDE の誤差が常に小さい」ではなく、**固定 λ での正しい有限変化、強膨張時の局所正値性、B の不連続な fallback を避けること**である。多少の費用増を許す方針なら C を推奨する。

## 厳密解の対象と導出

[Zhang et al., CASTRO II, §2.2, 式 (19)–(22), (25)–(28)](https://ccse.lbl.gov/Publications/wqzhang/castro2.pdf#page=3) の灰色輻射流体の双曲部分を使う。一次元・理想気体・`λ=f=1/3`・拡散/吸収なしでは

```math
D_t\rho=-\rho u_x,\quad
D_tu=-\frac{1}{\rho}(p+E_r/3)_x,\quad
D_tp=-\gamma p u_x,\quad
D_tE_r=-\frac43 E_r u_x.
```

最後の式は輻射移流 `∂x[(3-f)E_ru/2]` と混合座標系の仕事項 `-λu∂xE_r` を**両方**保持した結果である。連続の式と割り算して積分すると

```math
p=p_0(\rho/\rho_0)^\gamma,\qquad
E_r=E_{r0}(\rho/\rho_0)^{4/3}.
```

よって物質軌道上の有限密度比 `r=ρ*/ρK>0` に対する厳密値は `E*/EK=r^(4/3)`。現実装の局所候補は

```text
B: E*/EK = 1 + (4/3)(r−1)  （非正値なら A=1 へ fallback）
C: E*/EK = r^(4/3)
```

である。`r=1` の近くで `C−B=(2/9)(r−1)^2+O((r−1)^3)`。有限変化では常に `B<C` で、B は `r≤1/4` で非正値候補を作る。例: `r=0.1` では厳密値/C=`0.046416`、B 候補=`−0.2`、実装の B fallback=`1`。`r=0.5` では厳密値/C=`0.396850`、B=`0.333333`。`r=2` では厳密値/C=`2.519842`、B=`2.333333`。全値は [material_compression_exact.csv](material_compression_exact.csv)。

時間発展用には `γ=5/3`, `ρ0=1`, `p0=0.6`, `Er0=2` とし、`q=ρ/ρ0`, `A=γp0/ρ0=1`, `B0=4Er0/(9ρ0)=8/9` と置く。右向き音速と単純波の速度は

```math
c(q)=\sqrt{Aq^{2/3}+B_0q^{1/3}},\quad
u(q)=J(q^{1/3})-J(1),\quad
J(y)=3\left[\sqrt{y(Ay+B_0)}+\frac{B_0}{\sqrt A}
\operatorname{asinh}\sqrt{Ay/B_0}\right].
```

`dJ/dlnρ=c` なので右向き 3 特性のリーマン不変量を満たす。初期値 `q(ξ)=1+0.8 sin(2πξ)` の特性写像は `x=ξ+[u(q(ξ))+c(q(ξ))]t`。初回の特性交差は `t_s=0.0879986770`、比較時刻 `t=0.07=0.79547 t_s` は衝撃波形成前。写像を反転し、保存量 `(ρ,ρu,p/(γ−1)+ρu²/2,Er)` を 16 点 Gauss 積分して**厳密セル平均**を作った。32 点との最大差は N=32 で `5.20e-13`、N≥64 で `1.8e-15` 以下。初期セル平均の最大 L1 誤差は `1.05e-13`。解析・図の再生成は [analyze_strict_reference.py](analyze_strict_reference.py)。

もう一つの厳密解は、上記単純波を左右定数状態につないだ 3-family 希薄波。`ρL<ρR` とし、`s(q)=u(q)+c(q)`、`x0=0.5`、自己相似変数 `η=(x−x0)/t` に対し

```text
η≤s(ρL): 左状態
s(ρL)<η<s(ρR): s(ρ)=η を解いた fan 状態
η≥s(ρR): 右状態
```

とする。密度比 25 (`0.2→5`, `t=0.03`) と 10000 (`0.01→100`, `t=0.015`) を用いた。各セルの fan 端で積分区間を分割し、32 点と 64 点の Gauss 積分差は N=256 で最大 `1.1e-14`。解析器は [analyze_exact_rarefaction.py](analyze_exact_rarefaction.py)。

## 実行条件と結果

独立ブランチ `codex/wor239-star-20261228`、同一の倍精度/HDF5 倍精度 HLLC-FLD バイナリを使用。`fixed_flux_limiter=true` で `λ=f=1/3` を**厳密に固定**し、`cut_diff=true` と Planck 不透明度ゼロで拡散・吸収を除いた。`include_radiation_force=true`, `include_mixed_frame_terms=true`, `mixed_frame_transport=true` を維持し、輻射圧の力と仕事を有効にした。起動ログは `source_force=1`, `mixed_frame_source=1`, `mixed_frame_transport=1`, `riemann_pressure=1` を示す。CFL は滑らかな波で 0.08（確認用 0.04）、希薄波で 0.06。全ケースで Fatal Error なし、初期化以外の Newton は残差ゼロで 0 反復収束した。これは陰的拡散/熱交換を除いた厳密解試験の予想通りであり、強結合問題の収束保証を示さない。滑らかな波の質量・全エネルギー保存誤差は約 `5e-16` 以下。

以下は終了時刻の L1 セル平均誤差。`C/B<1` が C 優勢。

| 問題 | N | 変数 | B | C | C/B |
|---|---:|---|---:|---:|---:|
| 滑らかな強振幅波 | 32 | `Er` | 0.01467951 | 0.01471471 | 1.00240 |
| 滑らかな強振幅波 | 256 | `Er` | 0.0002496971 | 0.0002496976 | 1.000002 |
| 滑らかな強振幅波 | 256 | `vel1` | 0.0001866507 | 0.0001866481 | 0.999986 |
| 希薄波・密度比 25 | 32 | `Er` | 0.1187525 | 0.1171172 | 0.98623 |
| 希薄波・密度比 25 | 256 | `Er` | 0.01952123 | 0.01957364 | 1.00268 |
| 希薄波・密度比 10000 | 128 | `vel1` | 0.1424708 | 0.1418092 | 0.99536 |
| 希薄波・密度比 10000 | 256 | `Er` | 1.0553935 | 1.0553364 | 0.999946 |

全変数・全格子の値は [strict_reference_summary.csv](strict_reference_summary.csv)、詳細は `strict_reference_errors.csv`、`strict_cfl04_errors.csv`、`strict_fan25_errors.csv`、`strict_fan10000_errors.csv`。CFL 0.04 にしても、例えば滑らかな波 N=32 の `Er` C/B は `1.00241`（CFL 0.08 では `1.00240`）で順位は変わらない。結果図は [誤差比](strict_reference_bc_comparison.png)、[厳密解との波形](strict_reference_profile.png)、[収束](strict_reference_convergence.png)。実行入力・ログ・HDF5 は `strict_exact_runs.tar.gz`、実行スクリプトは [run_nonlinear_wave.sh](run_nonlinear_wave.sh) と [run_exact_rarefaction.sh](run_exact_rarefaction.sh)。

## 解釈と適用限界

滑らかな領域では面の HLLC 密度比 `r` は 1 に近い。B/C の差は `(r−1)^2` からなので、流束・時間積分・再構成の共通誤差に埋もれる。希薄波の不連続な初期面では差が大きくなりうるが、その面は全セルの一部で、fan 端の離散化や HLLC 波速誤差も残る。HLLC の `r` 自体は厳密な物質圧縮率ではないため、C の局所式が厳密でも全流束・全時間発展の誤差を単調には減らさない。今回は密度比 25 の粗い N=32 で C の `Er` が 1.38%良い一方、N=256 では B が 0.27%良い。**全 PDE における一様な精度優位は示されていない。**

可変 `λ` では一般に `f` と `λ` が異なり、[CASTRO II 式 (26)](https://ccse.lbl.gov/Publications/wqzhang/castro2.pdf#page=3) の `(3−f)/2=1+λ` は厳密な恒等式ではない。拡散・熱交換・衝撃波内部の非保存積も加わるため、単一の面 `λ` による `r^(1+λ)` は一般の厳密解ではない。この制約の下での実装選択として C を支持するが、可変 `λ` の衝撃波で C の誤差が常に B 以下とは主張しない。以前の XD 大格子比較で C の全壁時計増分は約 4〜5%であった（[LARGE_COST_EXACT_ja.md](LARGE_COST_EXACT_ja.md)）。
