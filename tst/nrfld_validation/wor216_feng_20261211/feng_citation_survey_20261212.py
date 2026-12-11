#!/usr/bin/env python3
"""Snapshot of OpenAlex-indexed works citing Feng et al. (2018)."""
import csv
from pathlib import Path
import requests

WORK='W2767124575'
URL=f'https://api.openalex.org/works?filter=cites:{WORK}&per-page=200&select=title,publication_year,doi,id'
response=requests.get(URL,timeout=30)
response.raise_for_status()
data=response.json()
rows=[]
for work in data['results']:
    title=work['title'].lower()
    if 'athena++ adaptive mesh refinement' in title:
        relevance='direct_existing_self_gravity_AMR'
    elif 'anisotropic diffusion' in title or 'diffusion equations' in title:
        relevance='diffusion_or_multigrid_related'
    elif 'adaptive multigrid' in title or 'adaptive, multigrid' in title:
        relevance='AMR_multigrid_related'
    else:
        relevance='citation_without_obvious_face_stencil_method'
    rows.append(dict(year=work['publication_year'],title=work['title'],
                     doi=work.get('doi') or '',openalex_id=work['id'],
                     title_screening=relevance))
rows.sort(key=lambda r:(-r['year'],r['title']))
out=Path(__file__).parent/'results'/'feng_citing_works_openalex_20261212.csv'
with out.open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
print('indexed citing works:',len(rows),'saved:',out)
