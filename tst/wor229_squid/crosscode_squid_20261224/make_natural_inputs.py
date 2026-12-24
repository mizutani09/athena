#!/usr/bin/env python3
"""Input-only, conservative configuration for connected weak scaling."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = {"athena": "input", "ramses": "input.nml",
         "amrvac": "input.par", "castro": "inputs"}


def one(text, pattern, replacement):
    updated, count = re.subn(pattern, replacement, text, count=1, flags=re.M)
    if count != 1:
        raise ValueError(f"Expected one match, found {count}: {pattern}")
    return updated


def configure(code, text):
    if code == "athena":
        before, section = text.split("<meshblock>", 1)
        block, after = section.split("<hydro>", 1)
        for axis in (1, 2, 3):
            block = one(block, rf"^(nx{axis}[ \t]*=[ \t]*)32[ \t]*$", rf"\g<1>64")
        return before + "<meshblock>" + block + "<hydro>" + after
    if code == "amrvac":
        for axis in (1, 2, 3):
            text = one(text, rf"^([ \t]*block_nx{axis}[ \t]*=[ \t]*)32[ \t]*$",
                       rf"\g<1>64")
        return text
    if code == "castro":
        text = one(text, r"^(amr\.max_grid_size[ \t]*=[ \t]*)32[ \t]*$", r"\g<1>64")
        # 1.0 and -1 are CASTRO 24.12 driver defaults. The old input used
        # 0.1 and 1 respectively, increasing steps and global reductions.
        text = one(text, r"^(castro\.init_shrink[ \t]*=[ \t]*)0\.1([ \t]+.*)?$",
                   r"\g<1>1.0\2")
        text = one(text, r"^(castro\.sum_interval[ \t]*=[ \t]*)1([ \t]+.*)?$",
                   r"\g<1>-1\2")
        # Keep the current solver tolerance for this initial input-only A/B.
        return text
    return text


def main():
    manifest = []
    for nodes in (1, 2, 4, 8):
        for code, filename in FILES.items():
            source = ROOT / "inputs" / f"weak_n{nodes}" / code / filename
            if not source.exists():
                continue
            target = ROOT / "inputs" / f"natural_n{nodes}" / code
            target.mkdir(parents=True, exist_ok=True)
            path = target / filename
            path.write_text(configure(code, source.read_text()))
            manifest.append((hashlib.sha256(path.read_bytes()).hexdigest(),
                             str(path.relative_to(ROOT))))
            setup_source = source.with_name("setup.json")
            if setup_source.exists():
                setup = json.loads(setup_source.read_text())
                setup["block"] = 64
                setup_path = target / "setup.json"
                setup_path.write_text(json.dumps(setup, indent=2) + "\n")
                manifest.append((hashlib.sha256(setup_path.read_bytes()).hexdigest(),
                                 str(setup_path.relative_to(ROOT))))
    (ROOT/"natural_inputs.sha256").write_text("".join(
        f"{digest}  {name}\n" for digest, name in manifest))
    print(f"Generated {len(manifest)} files")


if __name__ == "__main__":
    main()
