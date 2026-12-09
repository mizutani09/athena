#!/usr/bin/env python3
"""Add only periodic restart output to the matched N512 Mach 2 inputs."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import sys

from wor224_make_pulse_inputs import replace

HERE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else HERE / "wor224_mach2_short_inputs"
    if out.exists() and list(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("plm", "ppm"):
        label = f"n512_{name}"
        old = HERE / "wor224_mach2_full_inputs" / f"wor224_mach2_{label}.input"
        new = out / old.name
        original = old.read_text()
        revised = replace(original, "output4", "dt", 0.01)
        if revised == original or revised.count("dt          = 0.01") != 1:
            raise ValueError(f"unexpected restart replacement: {label}")
        new.write_text(revised)
        rows.append(dict(label=label, old_sha256=sha(old), new_sha256=sha(new),
                         only_changed_setting="output4/dt: 1e60 -> 0.01"))
    with (out / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(sha(out / "manifest.csv"))


if __name__ == "__main__":
    main()
