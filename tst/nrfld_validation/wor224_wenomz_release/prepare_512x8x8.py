#!/usr/bin/env python3
"""Derive matched 512x8x8 static/v1 pulse inputs from the validated 128 matrix."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "inputs128"
TARGET = ROOT / "inputs512x8x8"
TARGET.mkdir(exist_ok=True)
for method in ("plm", "ppm3f", "wenoz", "wenomz"):
    for frame in ("static", "v1_moving"):
        name = f"{frame}_{method}"
        text = (SOURCE / f"{name}.input").read_text()
        original = text
        mesh = re.search(r"(?ms)^<mesh>\n(.*?)(?=^<|\Z)", text)
        assert mesh is not None
        changed = re.sub(r"(?m)^nx1 = 128$", "nx1 = 512", mesh.group(1))
        # The existing FLD multigrid requires cubic cells. With x1 spanning
        # 1024 cm, dx1=2 cm, so eight transverse cells must span 16 cm.
        for key, value in (("x2min", "-8.0"), ("x2max", "8.0"),
                           ("x3min", "-8.0"), ("x3max", "8.0")):
            changed, count = re.subn(rf"(?m)^{key} = [^\n]+$",
                                     f"{key} = {value}", changed)
            assert count == 1, key
        assert changed != mesh.group(1)
        text = text[:mesh.start(1)] + changed + text[mesh.end(1):]
        text = re.sub(r"(?m)^problem_id = .*?$",
                      f"problem_id = wor224_512x8x8_{name}", text)
        assert "<output4>" not in text
        text += "\n<output4>\nfile_type = rst\ndcycle = 1000000\nnext_time = 906.75278\n"
        assert text != original
        (TARGET / f"{name}.input").write_text(text)
print(f"wrote {len(list(TARGET.glob('*.input')))} inputs in {TARGET}")
