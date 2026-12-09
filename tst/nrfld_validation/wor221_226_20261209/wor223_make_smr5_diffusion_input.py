#!/usr/bin/env python3
"""Build a five-level fixed-SMR pure-diffusion case from the WOR-221 AMR input."""
import argparse
from pathlib import Path


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected exactly one {old!r}, got {text.count(old)}')
    return text.replace(old, new)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    text=a.base.read_text()
    text=replace(text,'problem_id = n64_amr','problem_id = wor223_smr5_diffusion')
    text=replace(text,'dcycle    = 1','dcycle    = 1000000')
    text=replace(text,'dcycle = 1','dcycle = 1000000')
    text=replace(text,'nlim       = 1000','nlim       = 3')
    text=replace(text,'nx1        = 64','nx1        = 128')
    text=replace(text,'nx2        = 8','nx2        = 128')
    text=replace(text,'nx3        = 8','nx3        = 128')
    text=replace(text,'x2max      = 0.125','x2max      = 1.0')
    text=replace(text,'x3max      = 0.125','x3max      = 1.0')
    text=replace(text,'<meshblock>\nnx1 = 8\nnx2 = 8\nnx3 = 8',
                 '<meshblock>\nnx1 = 16\nnx2 = 16\nnx3 = 16')
    a0=text.index('# Fine region 0.25')
    a1=text.index('<hydro>',a0)
    regions=[]
    for level in range(1,6):
        half=2.0**(-level-1)
        lo,hi=0.5-half,0.5+half
        regions.append(f'<refinement{level}>\nlevel = {level}\n'+
                       ''.join(f'x{axis}min = {lo:.12g}\n'
                               f'x{axis}max = {hi:.12g}\n'
                               for axis in (1,2,3)))
    text=text[:a0]+'\n'.join(regions)+'\n'+text[a1:]
    text+='\n<performance>\nenabled = true\nwarmup = 1\n'
    a.out.write_text(text)


if __name__=='__main__':main()
