#!/usr/bin/env python3
"""Build a self-contained Japanese integration handoff from its Markdown source."""
import base64
from pathlib import Path

from markdown_it import MarkdownIt

here = Path(__file__).resolve().parent
source = here / 'INTEGRATION_GUIDE_JA_20261214.md'
figure = here / 'results/guard_n128_reference_20261214.png'
destination = here / 'results/guard_integration_guide_ja_20261214.html'
body = MarkdownIt('commonmark').enable('table').render(source.read_text())
schematic = '''<figure><svg viewBox="0 0 920 275" role="img"
aria-label="粗細境界の法線方向のセル配置と接線方向の四つの細面">
<rect width="920" height="275" fill="#fbfdff"/>
<text x="35" y="31" font-size="18" fill="#17212b">法線方向：境界を横切る勾配</text>
<rect x="45" y="73" width="168" height="144" fill="#dbeafe" stroke="#32659a" stroke-width="2"/>
<rect x="213" y="73" width="84" height="144" fill="#d7f4e7" stroke="#288a64" stroke-width="2"/>
<rect x="297" y="73" width="84" height="144" fill="#d7f4e7" stroke="#288a64" stroke-width="2"/>
<text x="126" y="150" text-anchor="middle" font-size="22">C</text>
<text x="255" y="150" text-anchor="middle" font-size="22">F0</text>
<text x="339" y="150" text-anchor="middle" font-size="22">F1</text>
<text x="128" y="240" text-anchor="middle" font-size="17">幅 2h</text>
<text x="255" y="240" text-anchor="middle" font-size="17">幅 h</text>
<text x="340" y="240" text-anchor="middle" font-size="17">幅 h</text>
<text x="213" y="61" text-anchor="middle" font-size="16" fill="#b45309">粗細境界</text>
<text x="490" y="31" font-size="18" fill="#17212b">接線方向：粗い一面に細い四面</text>
<rect x="570" y="65" width="160" height="160" fill="#dbeafe" stroke="#32659a" stroke-width="2"/>
<path d="M650 65V225 M570 145H730" stroke="#288a64" stroke-width="2"/>
<circle cx="650" cy="145" r="5" fill="#32659a"/>
<circle cx="610" cy="105" r="4" fill="#288a64"/>
<circle cx="690" cy="105" r="4" fill="#288a64"/>
<circle cx="610" cy="185" r="4" fill="#288a64"/>
<circle cx="690" cy="185" r="4" fill="#288a64"/>
<text x="650" y="252" text-anchor="middle" font-size="16">各subfaceで C から Cₜ を推定</text>
</svg><figcaption>左では法線方向に粗いセル C と細いセル F0・F1 が並ぶ。右では接線方向から同じ境界面を見ており、粗い面の中心値 C を四つのsubface位置へ移す。</figcaption></figure>'''
body = body.replace('<h2>1. 何を補間しているのか</h2>',
                    '<h2>1. 何を補間しているのか</h2>' + schematic)
encoded = base64.b64encode(figure.read_bytes()).decode('ascii')
img = ('<figure><img alt="root 64/128 SMR と uniform 256 参照の誤差比較" '
       f'src="data:image/png;base64,{encoded}"><figcaption>'
       '左：使用セル数とuniform 256³との差。右：基底128³の元の5方式の誤差を現行法で規格化。'
       '左の2点から空間収束次数を読まない。</figcaption></figure>')
marker = '<h2>3. 正値性・結合・restartで判断が変わる</h2>'
body = body.replace(marker, img + marker)
style = '''body{font-family:system-ui,-apple-system,"Noto Sans JP",sans-serif;
max-width:1120px;margin:2rem auto;padding:0 1rem;line-height:1.75;color:#17212b}
h1{font-size:1.8rem;line-height:1.3}h2{font-size:1.35rem;margin-top:2.2rem;
padding-bottom:.25rem;border-bottom:1px solid #cbd5e1}
p{margin:.8rem 0}table{border-collapse:collapse;width:100%;font-size:.91rem;
display:block;overflow-x:auto}th,td{border-bottom:1px solid #cbd5e1;padding:.43rem .55rem;
vertical-align:top;text-align:left;white-space:nowrap}td:nth-child(3),td:nth-child(4),
td:nth-child(5),td:nth-child(6){font-variant-numeric:tabular-nums}
thead{background:#eef2f6}pre{background:#f2f5f8;padding:1rem;overflow:auto;
line-height:1.5}code{background:#f2f5f8;padding:.1rem .22rem}pre code{padding:0}
figure{margin:2rem 0}img{max-width:100%;height:auto}figcaption{color:#516171;
font-size:.88rem}strong{color:#0f4c81}li{margin:.35rem 0}'''
destination.write_text('<!doctype html><html lang="ja"><head><meta charset="utf-8">'
                       '<meta name="viewport" content="width=device-width,initial-scale=1">'
                       '<title>WOR-216 AMR補間：理解と統合判断</title><style>' + style +
                       '</style></head><body>' + body + '</body></html>')
print(destination)
