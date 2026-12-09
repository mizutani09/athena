#!/usr/bin/env python3
"""Generate a matched 4-reconstruction × 2-integrator pulse matrix."""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "wor224_pulse_full128_inputs"
ORDERS = ("3", "3f", "3c", "wenoz")
INTEGRATORS = ("rk2", "rk3")
FRAMES = ("static", "moving")


def replace(text: str, section: str, key: str, value: object) -> str:
    match = re.search(rf"(?ms)(^<{section}>\s*\n)(.*?)(?=^<|\Z)", text)
    if match is None:
        raise ValueError(f"missing section {section}")
    body = match.group(2)
    pattern = rf"(?m)^({re.escape(key)}\s*=\s*)[^\n]*(?:\n|$)"
    if re.search(pattern, body) is None:
        raise ValueError(f"missing {section}/{key}")
    body = re.sub(pattern, lambda m: f"{m.group(1)}{value}\n", body, count=1)
    return text[:match.start(2)] + body + text[match.end(2):]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot-steps", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for frame in FRAMES:
        base = (BASE / f"wor224_pulse_{frame}_ppm.input").read_text()
        for order in ORDERS:
            for integrator in INTEGRATORS:
                label = f"{frame}_{order}_{integrator}"
                text = base
                changes = [
                    ("job", "problem_id", f"wor224_matrix_{label}"),
                    ("time", "xorder", order),
                    ("time", "integrator", integrator),
                ]
                if args.pilot_steps:
                    changes += [
                        ("time", "nlim", args.pilot_steps),
                        ("output2", "dt", -1),
                        ("output2", "dcycle", args.pilot_steps),
                        ("output3", "dt", -1),
                        ("output3", "dcycle", args.pilot_steps),
                    ]
                for section, key, value in changes:
                    text = replace(text, section, key, value)
                path = args.output / f"{label}.input"
                path.write_text(text)
                print(label, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
