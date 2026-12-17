#!/usr/bin/env python3
"""Write a paste-ready Japanese handoff using the final matched CSV."""
import csv
import re
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
with (HERE/'cfl2_comparison.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==32
base='file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_rk2_20261217/tst/nrfld_validation/wor214_rk2_cfl2_20261217/'


def series(case,mode,label):
    rr=[r for r in rows if r['case']==case and r['mode']==mode and
        (r['source_series']==label or
         (label=='reduced' and r['source_series']=='reduced_reused'))]
    rr.sort(key=lambda r:int(r['nx']))
    assert [int(r['nx']) for r in rr]==[64,128,256,512]
    return rr


def power(rr,key):
    return -np.polyfit(np.log([int(r['nx']) for r in rr]),
                       np.log([abs(float(r[key])) for r in rr]),1)[0]


lines=['# 論文図チャットへの共有文：RK2・CFL∝N⁻¹系列','',
       '以下をそのまま貼り付けられます。','','---','',
       'WOR-214のRadiative MHD waveをRK2で追加検証しました。N=64/128/256/512でCFL=0.2/0.1/0.05/0.025とし、解像度を2倍にするたび実測dtを約1/4にした系列です。N=64は既存RK2のraw dataを再利用し、weak/strong × fast/slowのN=128/256/512を新規計算しました。Alfvénは輻射線形ブロックから分離し、既存RK2・CFL一定系列の複素Fourier誤差がほぼ2次なので、今回再計算していません。','',
       '密度Fourier振幅の1周期fitによる減衰率超過 `100(Γnum/Γtheory−1)` [%] の結果は次のとおりです。','',
       '| 背景・mode | 低CFL N64→128→256→512 [%] | 4点観測傾き | CFL一定の4点傾き |',
       '| --- | --- | ---: | ---: |']
for case in ('strong','weak'):
    for mode in ('fast','slow'):
        a=series(case,mode,'standard');b=series(case,mode,'reduced')
        values=' → '.join(f'{100*float(r["gamma_relative_error"]):.4f}' for r in b)
        lines.append(f'| {case} {mode} | {values} | N⁻{power(b,"gamma_relative_error"):.3f} | N⁻{power(a,"gamma_relative_error"):.3f} |')
lines += ['',
          'CFL一定では全dt陰的FLD更新・分割の1次時間誤差が残ると約N⁻¹になり、今回のdt∝N⁻²系列では時間項と空間2次項がともに約N⁻²になります。実測平均dtの隣接N比は全4条件でほぼ4です。既存のstrong fast固定N・dt対照でも、相対減衰率誤差のdtに対する傾きはN=64で54.566、N=512で54.514（code timeの逆数）とほぼ同じでした。N=512の既存2点から低CFL runの誤差を0.117612%と予測し、実測は0.117706%でした。この説明は実測と整合しますが、4点の傾きだけから空間と時間の係数を個別に決めたわけではありません。','',
          '低CFL系列の位相速度相対誤差の4点観測傾きは次のとおりです。']
for case in ('strong','weak'):
    for mode in ('fast','slow'):
        b=series(case,mode,'reduced')
        lines.append(f'- {case} {mode}: N⁻{power(b,"phase_speed_relative_error"):.3f}')
lines += ['',
          '図の元データは `'+base+'cfl2_comparison.csv`、新規run単位の解析は `'+base+'wave_summary.csv`、比較図は `'+base+'figure_cfl2_damping.pdf`、`'+base+'figure_cfl2_phase.pdf`、実測dt図は `'+base+'figure_cfl2_actual_dt.pdf` です。編集元は同じ場所の `make_figures.py`、自己完結した日本語解説は `'+base+'WOR214_RK2_CFL2_report.html`、raw HDF/input/logは `file://wsl.localhost/Ubuntu/home/kosuke/simulation/wor214_rk2_cfl2_runs_20261217/` にあります。既存VL2/RK2図とAlfvénの元データは `file://wsl.localhost/Ubuntu/home/kosuke/simulation/athena_wor214_rk2_20261217/tst/nrfld_validation/wor214_rk2_20261217/` を参照してください。','',
          'strong slow N=512の初回は `nlim=100000` の停止上限に達したため、物理・CFLを変えず `nlim=200000` で再実行しました。失敗runのログと部分HDFは `file://wsl.localhost/Ubuntu/home/kosuke/simulation/wor214_rk2_cfl2_failed_20261217/` に保存しています。solver固定commitは `54494e9ee31c8abf87e2a7b9429748516383dd5d`。production solver、default設定、論文TeX・採用済みFigureは変更していません。','',
          '---','',
          '## 再生成', '',
          '```bash',
          'cd /home/kosuke/simulation/athena_wor214_rk2_20261217',
          'python3 tst/nrfld_validation/wor214_rk2_cfl2_20261217/analyze.py',
          'python3 tst/nrfld_validation/wor214_rk2_cfl2_20261217/compare.py',
          'python3 tst/nrfld_validation/wor214_rk2_cfl2_20261217/make_figures.py',
          'python3 tst/nrfld_validation/wor214_rk2_cfl2_20261217/make_report.py',
          'python3 tst/nrfld_validation/wor214_rk2_cfl2_20261217/make_handoff.py',
          '```','']
content=re.sub(r'`(file://[^`]+)`',r'\1','\n'.join(lines))
(HERE/'PLOT_CHAT_HANDOFF.md').write_text(content)
print('Wrote paste-ready handoff')
