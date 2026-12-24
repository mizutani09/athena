#!/usr/bin/env python3
"""Tile the validated 256^3 wave with fixed cell width and wave vector."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
BOX = 3.7416573867739413
GRIDS = {1: (256, 256, 256), 2: (256, 256, 512),
         4: (256, 512, 512), 8: (512, 512, 512)}
FILES = {"athena": "input", "ramses": "input.nml",
         "amrvac": "input.par", "castro": "inputs"}


def one(text, pattern, value):
    updated, count = re.subn(pattern, value, text, count=1, flags=re.M)
    if count != 1:
        raise ValueError(f"Expected one occurrence: {pattern}; found {count}")
    return updated


def derive(code, text, dims):
    if code == "athena":
        for axis, size in enumerate(dims, 1):
            text = one(text, rf"^(nx{axis}[ \t]*=[ \t]*)256[ \t]*$", rf"\g<1>{size}")
            text = one(text, rf"^(x{axis}max[ \t]*=[ \t]*){BOX}[ \t]*$",
                       rf"\g<1>{BOX * size / 256:.16g}")
            text = one(text, rf"^(mode_{'xyz'[axis-1]}[ \t]*=[ \t]*){axis}[ \t]*$",
                       rf"\g<1>{axis * size // 256}")
    elif code == "amrvac":
        for axis, size in enumerate(dims, 1):
            text = one(text, rf"^([ \t]*domain_nx{axis}[ \t]*=[ \t]*)256[ \t]*$",
                       rf"\g<1>{size}")
            text = one(text, rf"^([ \t]*xprobmax{axis}[ \t]*=[ \t]*){BOX}d0[ \t]*$",
                       rf"\g<1>{BOX * size / 256:.16g}d0")
    elif code == "castro":
        text = one(text, r"^(amr\.n_cell[ \t]*=[ \t]*)256 256 256[ \t]*$",
                   rf"\g<1>{dims[0]} {dims[1]} {dims[2]}")
        text = one(text, rf"^(geometry\.prob_hi[ \t]*=[ \t]*){BOX} {BOX} {BOX}[ \t]*$",
                   rf"\g<1>{' '.join(f'{BOX * n / 256:.16g}' for n in dims)}")
    elif code == "ramses":
        if len(set(dims)) != 1:
            raise ValueError("This RAMSES fork only supports a cubic root grid")
        level = 8 if dims[0] == 256 else 9
        text = one(text, r"^(levelmin[ \t]*=[ \t]*)8[ \t]*$", rf"\g<1>{level}")
        text = one(text, r"^(levelmax[ \t]*=[ \t]*)8[ \t]*$", rf"\g<1>{level}")
        text = one(text, rf"^(boxlen[ \t]*=[ \t]*){BOX}d0[ \t]*$",
                   rf"\g<1>{BOX * dims[0] / 256:.16g}d0")
    return text


def main():
    manifest = []
    for nodes, dims in GRIDS.items():
        for code, filename in FILES.items():
            if code == "ramses" and nodes in (2, 4):
                continue
            src = ROOT / "inputs" / "strong_n256" / code
            dst = ROOT / "inputs" / f"weak_n{nodes}" / code
            dst.mkdir(parents=True, exist_ok=True)
            data = derive(code, (src / filename).read_text(), dims)
            path = dst / filename
            path.write_text(data)
            manifest.append((hashlib.sha256(path.read_bytes()).hexdigest(), str(path.relative_to(ROOT))))
            setup_src = src / "setup.json"
            if setup_src.exists():
                setup = json.loads(setup_src.read_text())
                setup.update(n=dims[0], dims=dims, block=32,
                             box_lengths=[BOX * n / 256 for n in dims],
                             physical_wave_box=BOX)
                setup_path = dst / "setup.json"
                setup_path.write_text(json.dumps(setup, indent=2) + "\n")
                manifest.append((hashlib.sha256(setup_path.read_bytes()).hexdigest(),
                                 str(setup_path.relative_to(ROOT))))
    (ROOT / "weak_inputs.sha256").write_text("".join(f"{h}  {p}\n" for h, p in manifest))
    print("Generated", len(manifest), "files")


if __name__ == "__main__":
    main()
