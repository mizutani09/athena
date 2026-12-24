#!/usr/bin/env python3
"""Derive comparable pilot and fixed-grid inputs from validated XD inputs."""
from pathlib import Path
import hashlib
import json
import re
import sys

root = Path(sys.argv[1]).resolve()
sources = {
    "athena": (root / "runs/athena_n256/input", "input"),
    "ramses": (root / "runs/ramses_n256/input.nml", "input.nml"),
    "amrvac": (root / "runs/amrvac_n256/input.par", "input.par"),
    "castro": (root / "runs/castro_n256/inputs", "inputs"),
}


def replace_one(text, pattern, replacement):
    result, count = re.subn(pattern, replacement, text, count=1, flags=re.M)
    if count != 1:
        raise ValueError(f"Expected one match for {pattern!r}, got {count}")
    return result


def make(code, base, cells, block):
    if code == "athena":
        for axis in range(1, 4):
            base = replace_one(base, rf"^(nx{axis}\s*=\s*)256[ \t]*$", rf"\g<1>{cells}")
        before, tail = base.split("<meshblock>", 1)
        section, after = tail.split("<hydro>", 1)
        for axis in range(1, 4):
            section = replace_one(section, rf"^(nx{axis}\s*=\s*)64[ \t]*$", rf"\g<1>{block}")
        return before + "<meshblock>" + section + "<hydro>" + after
    if code == "ramses":
        level = {64: 6, 256: 8}[cells]
        return replace_one(base, r"^(levelmin\s*=\s*)8[ \t]*$", rf"\g<1>{level}") \
            .replace("levelmax=8", f"levelmax={level}", 1)
    if code == "amrvac":
        for axis in range(1, 4):
            base = replace_one(base, rf"^(\s*domain_nx{axis}\s*=\s*)256[ \t]*$", rf"\g<1>{cells}")
            if block != 64:
                base = replace_one(base, rf"^(\s*block_nx{axis}\s*=\s*)64[ \t]*$", rf"\g<1>{block}")
        return base
    if code == "castro":
        base = replace_one(base, r"^(amr\.n_cell\s*=\s*)256 256 256[ \t]*$",
                           rf"\g<1>{cells} {cells} {cells}")
        if block != 64:
            base = replace_one(base, r"^(amr\.max_grid_size\s*=\s*)64[ \t]*$", rf"\g<1>{block}")
        return base
    raise ValueError(code)


for series, cells, block in (("pilot_n64", 64, 64), ("strong_n256", 256, 32)):
    for code, (src, filename) in sources.items():
        text = make(code, src.read_text(), cells, block)
        path = root / "inputs" / series / code / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
        setup_src = {
            "athena": "athena_n256_sixteenth_rk3",
            "amrvac": "amrvac_n256_sixteenth",
            "castro": "castro24_n256_sixteenth",
        }.get(code)
        if setup_src and (root / "setups" / f"{setup_src}.json").exists():
            setup = json.loads((root / "setups" / f"{setup_src}.json").read_text())
            setup["n"] = cells
            if code == "amrvac":
                setup["block"] = block
            setup_path = path.with_name("setup.json")
            setup_path.write_text(json.dumps(setup, indent=2) + "\n")
            print(hashlib.sha256(setup_path.read_bytes()).hexdigest(), setup_path)
