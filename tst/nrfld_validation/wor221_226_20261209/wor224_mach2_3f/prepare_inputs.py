#!/usr/bin/env python3
"""Derive Mach-2 xorder=3f cases from the completed xorder=3 controls."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCES = {
    256: (BASE / "wor224_mach2_full_inputs/wor224_mach2_n256_ppm.input",
          "7c8ff3cca0c159b68f8dd72ad8fd65e77020b731d8b5ca98fccd65929cb24384"),
    512: (BASE / "wor224_mach2_short_inputs/wor224_mach2_n512_ppm.input",
          "8ee8d8e92501429e5f49695241996629f124073ac1a43d591208709eee5f2cac"),
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def one(text: str, pattern: str, replacement: str) -> str:
    text, count = re.subn(pattern, replacement, text, count=1, flags=re.M)
    if count != 1:
        raise ValueError(f"Expected one match: {pattern}")
    return text


def main() -> None:
    out = HERE / "inputs"
    out.mkdir(exist_ok=True)
    for n, (path, expected) in SOURCES.items():
        source = path.read_bytes()
        if sha(source) != expected:
            raise ValueError(f"Source input changed: {path}")
        text = source.decode()
        text = one(text, r"^xorder\s*=\s*3\s*$", "xorder     = 3f")
        text = one(text, rf"^problem_id\s*=\s*wor224_mach2_n{n}_ppm\s*$",
                   f"problem_id = wor224_mach2_n{n}_3f")
        full = out / f"n{n}_3f_full.input"
        full.write_text(text)
        print(full, sha(full.read_bytes()))
        if n == 256:
            pilot = one(text, r"^nlim\s*=\s*-1\s*$", "nlim       = 100")
            pilot = one(pilot, r"^problem_id\s*=\s*wor224_mach2_n256_3f\s*$",
                        "problem_id = wor224_mach2_n256_3f_pilot100")
            pilot_path = out / "n256_3f_pilot100.input"
            pilot_path.write_text(pilot)
            print(pilot_path, sha(pilot_path.read_bytes()))


if __name__ == "__main__":
    main()
