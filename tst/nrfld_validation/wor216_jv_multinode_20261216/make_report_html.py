#!/usr/bin/env python3
"""Create a standalone Japanese report from the auditable Markdown and figure."""
import base64
from pathlib import Path

from markdown_it import MarkdownIt


HERE = Path(__file__).resolve().parent
md = (HERE / "REPORT_JA.md").read_text()
body = MarkdownIt("commonmark").enable("table").render(md)
figure = HERE / "results/figure_five_node_jv.png"
img = base64.b64encode(figure.read_bytes()).decode("ascii")
default_figure = HERE / "results/figure_default5.png"
default_img = base64.b64encode(default_figure.read_bytes()).decode("ascii")
face_figure = HERE / "results/figure_face_2_5_nodes.png"
face_img = base64.b64encode(face_figure.read_bytes()).decode("ascii")
guard_figure = HERE / "results/figure_guard_five.png"
guard_img = base64.b64encode(guard_figure.read_bytes()).decode("ascii")
guard_default_figure = HERE / "results/figure_guard_default5.png"
guard_default_img = base64.b64encode(guard_default_figure.read_bytes()).decode("ascii")
ready_figure = HERE / "results/figure_guard_ready5.png"
ready_img = base64.b64encode(ready_figure.read_bytes()).decode("ascii")
post_true_figure = HERE / "results/figure_post_sweep_true.png"
post_true_img = base64.b64encode(post_true_figure.read_bytes()).decode("ascii")
html = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<title>WOR-216/232: 界面Jvとguarded補間の物理・5ノード性能評価</title>
<style>
body{{font-family:Georgia,'Noto Serif CJK JP',serif;line-height:1.65;
     max-width:1120px;margin:2rem auto;padding:0 1.4rem;color:#222}}
h1,h2,h3{{line-height:1.25}} h1{{font-size:1.8rem}} h2{{font-size:1.35rem;margin-top:2rem}}
table{{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.93rem}}
th,td{{border-bottom:1px solid #bbb;padding:.45rem .6rem;text-align:left}}
th{{background:#f3f5f7}} code{{background:#f4f4f4;padding:.05rem .2rem}}
figure{{margin:1.5rem 0}} img{{max-width:100%;height:auto}}
figcaption{{font-size:.9rem;color:#444}}
@media print{{body{{max-width:none;margin:0}}}}
</style></head><body>
<figure><img alt="guard統合候補の5ノード直接時間比" src="data:image/png;base64,{ready_img}">
<figcaption>統合候補の実用設定。guardなしはpost=16、guardありはpost=0。各3組の実測値と中央値。wideとsharpで反復回数の効果が逆向きになる。</figcaption></figure>
<figure><img alt="guard有無と後段平滑化回数による真のSchur残差" src="data:image/png;base64,{post_true_img}">
<figcaption>32 MPI rank・1-stepの実際のSchur作用素残差。guardなしでは低下し、guardありでは最初の1掃引で約7700倍増加する。</figcaption></figure>
<figure><img alt="通常MG設定での5ノードFLD solver時間比" src="data:image/png;base64,{default_img}">
<figcaption>通常の多階層MG設定（post-Schur sweeps=16）、5ノード、560 MPI ranks、各3組。点は実測、黒線は中央値。</figcaption></figure>
<figure><img alt="通常MG設定でのguard付き補間の時間比" src="data:image/png;base64,{guard_default_img}">
<figcaption>通常設定（post-Schur sweeps=16）でのguard有効/無効の複合効果。境界面限定版を両条件に使用。wideではNewton反復増加により約3.29倍になった。</figcaption></figure>
<figure><img alt="5ノードでのFLD solver時間比" src="data:image/png;base64,{img}">
<figcaption>実験設定（post-Schur sweeps=0）、5ノード、560 MPI ranks、各3組。同じrepeatの基準版に対するFLD solver時間比。黒線は中央値。</figcaption></figure>
<figure><img alt="境界面限定moment計算の2・5ノード時間比" src="data:image/png;base64,{face_img}">
<figcaption>同じrepeatのgate版に対する境界面限定版のFLD solver時間比。点は全3組、線は中央値。</figcaption></figure>
<figure><img alt="guarded補間とJv補正の5ノード複合効果" src="data:image/png;base64,{guard_img}">
<figcaption>guarded補間branchの同一binaryでflagだけ切り替えた結果。guard有効時のJv修正も含む複合効果。</figcaption></figure>
{body}
</body></html>"""
(HERE / "results/report_ja.html").write_text(html)
