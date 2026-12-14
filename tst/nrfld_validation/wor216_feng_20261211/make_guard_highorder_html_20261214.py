#!/usr/bin/env python3
"""Make a self-contained local HTML report from the reviewable Markdown."""
import base64
import html
import re
from pathlib import Path

here = Path(__file__).resolve().parent
report = (here / 'REPORT_GUARD_HIGHORDER_20261214.md').read_text()
out = here / 'results' / 'guard_highorder_validation_ja_20261214.html'


def inline(text):
    result = html.escape(text)
    result = re.sub(r'`([^`]+)`', r'<code>\1</code>', result)
    result = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', result)
    return result


parts = []
paragraph = []
table = []


def flush_paragraph():
    if paragraph:
        parts.append('<p>' + inline(' '.join(paragraph)) + '</p>')
        paragraph.clear()


def flush_table():
    if table:
        header = [v.strip() for v in table[0].strip('|').split('|')]
        rows = [[v.strip() for v in line.strip('|').split('|')]
                for line in table[2:]]
        parts.append('<table><thead><tr>' + ''.join(f'<th>{inline(v)}</th>' for v in header)
                     + '</tr></thead><tbody>' + ''.join(
                         '<tr>' + ''.join(f'<td>{inline(v)}</td>' for v in row) + '</tr>'
                         for row in rows) + '</tbody></table>')
        table.clear()


for line in report.splitlines():
    if line.startswith('|'):
        flush_paragraph()
        table.append(line)
        continue
    flush_table()
    if line.startswith('# '):
        flush_paragraph(); parts.append(f'<h1>{inline(line[2:])}</h1>')
    elif line.startswith('## '):
        flush_paragraph(); parts.append(f'<h2>{inline(line[3:])}</h2>')
    elif line.strip():
        paragraph.append(line.strip())
    else:
        flush_paragraph()
flush_paragraph(); flush_table()

images = []
for stem, caption in [('guard_highorder_cube_20261214',
                       'Global and interface-band error; the N=64 control shares the same physical setup.'),
                      ('guard_highorder_iterations_20261214',
                       'Total FGMRES iterations across 12 steps; a failed case has no point.'),
                      ('guard_n128_reference_20261214',
                       'Root 64/128 SMR errors against the finite uniform-256 reference; the right panel compares methods at root 128.')]:
    path = here / 'results' / f'{stem}.png'
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    images.append(f'<figure><img src="data:image/png;base64,{encoded}" alt="{caption}">'
                  f'<figcaption>{caption}</figcaption></figure>')
text = '''<aside style="background:#f0f6ff;border-left:4px solid #2b6cb0;padding:.8rem 1rem">
<strong>日本語要約（暫定）</strong><p>中央立方体を細分化した3次元の非線形輻射拡散で、
ガード付き法線二次補間は係数比10で現行法よりL1誤差を25.5%、100で73.5%下げました。
法線三次・直接face法の追加改善は条件依存です。Fengのpoint-value QIF Λは係数比10で
収束失敗し、100では反復数が大幅に増えました。</p>
<p>ガード付き試作は結合計算と動的再格子化を完走し、総エネルギーを丸め誤差程度で保存しました。
ただし固定SMRのrestartで最終場に2.17×10⁻⁸の差があり、現行法では差がありません。
追跡計算で、静的格子の初回に未初期化の粗側値を読んだまま面選択を固定することを確認しました。
初期化前の選択を記録しない診断操作で差はゼロになりましたが、これは正式な修正ではありません。
面選択の寿命管理を直すまで統合・既定化は勧めません。128³基底格子の計算は5方式で完走し、
uniform 256³参照解との比較ではガード二次が最小誤差でした。L1は現行比35.7%減ですが、
初回cache欠陥を避けた同一224-rank診断でも35.6%減で順位は変わりません。
他の高次候補との差は約1%です。下の英文本文に条件と限界を記載します。</p></aside>''' + '\n'.join(parts)
insert_at = text.find('<h2>Coupling')
if insert_at >= 0:
    text = text[:insert_at] + '\n'.join(images[:2]) + text[insert_at:]
else:
    text += '\n'.join(images[:2])
insert_at = text.find('<h2>Larger resolution')
if insert_at >= 0:
    text = text[:insert_at] + images[2] + text[insert_at:]
else:
    text += images[2]
document = f'''<!doctype html><html lang="ja"><head><meta charset="utf-8">
<title>WOR-216 guarded and high-order validation, 2026-12-14</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2.5rem auto;
padding:0 1.2rem;line-height:1.65;color:#17212b}}h1,h2{{line-height:1.25}}
h1{{font-size:1.75rem}}h2{{font-size:1.3rem;margin-top:2rem}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}
th,td{{border-bottom:1px solid #cbd5e1;padding:.4rem;text-align:right}}
th:first-child,td:first-child{{text-align:left}}thead{{background:#eef2f6}}
figure{{margin:2rem 0}}img{{max-width:100%;height:auto}}figcaption{{font-size:.85rem;color:#536171}}
code{{background:#eef2f6;padding:.1em .25em}}p{{margin:.75rem 0}}</style></head>
<body>{text}</body></html>'''
out.write_text(document)
print(out)
