#!/usr/bin/env python3
"""Rebuild the Japanese WOFF2 subset after editing index.html.

Requires fontTools and brotli. The source font is Noto Sans JP (SIL OFL 1.1).
On this WSL host it is available from the Windows font directory.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--font',type=Path,
                        default=Path('/mnt/c/Windows/Fonts/NotoSansJP-VF.ttf'))
    args=parser.parse_args()
    if not args.font.is_file():
        parser.error(f'font not found: {args.font}; pass --font /path/to/NotoSansJP-VF.ttf')
    here=Path(__file__).resolve().parent
    subprocess.run([sys.executable,'-m','fontTools.subset',str(args.font),
                    '--text-file='+str(here/'index.html'),
                    '--output-file='+str(here/'worjp.woff2'),
                    '--flavor=woff2','--layout-features=*','--no-hinting'],
                   check=True)


if __name__=='__main__':
    main()
