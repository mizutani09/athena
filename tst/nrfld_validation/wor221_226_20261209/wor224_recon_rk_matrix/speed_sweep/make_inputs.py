#!/usr/bin/env python3
"""Create moving-frame pulse inputs at larger imposed speeds.

The existing v0=0 static runs are reused; no new static calculation is needed.
Only v0, job ID, and (for pilots) output scheduling and cycle limit change.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "inputs_full"
ORDERS = ("3", "3f", "3c", "wenoz")
RKS = ("rk2", "rk3")
SPEEDS = {"v4": "4.0e6", "v8": "8.0e6"}


def replace(text: str, section: str, key: str, value: str) -> str:
    section_match = re.search(rf"(?ms)(^<{section}>\s*\n)(.*?)(?=^<|\Z)", text)
    if section_match is None:
        raise ValueError(f"missing section {section}")
    body = section_match.group(2)
    pattern = rf"(?m)^({re.escape(key)}\s*=\s*)[^\n]*(?:\n|$)"
    if len(re.findall(pattern, body)) != 1:
        raise ValueError(f"expected one {section}/{key}")
    body = re.sub(pattern, lambda match: f"{match.group(1)}{value}\n", body)
    return text[:section_match.start(2)] + body + text[section_match.end(2):]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot-steps", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for speed_tag, speed in SPEEDS.items():
        if args.pilot_steps and speed_tag != "v8":
            continue
        for order in ORDERS:
            for rk in RKS:
                label = f"moving_{order}_{rk}"
                base = (BASE / f"{label}.input").read_text()
                if not re.search(r"(?m)^v0 = 1\.0e6$", base):
                    raise ValueError(f"unexpected source speed: {label}")
                text = replace(base, "problem", "v0", speed)
                text = replace(text, "job", "problem_id",
                               f"wor224_speed_{speed_tag}_{order}_{rk}")
                if args.pilot_steps:
                    text = replace(text, "time", "nlim", str(args.pilot_steps))
                    for section in ("output2", "output3"):
                        text = replace(text, section, "dt", "-1")
                        text = replace(text, section, "dcycle", str(args.pilot_steps))
                path = args.output / f"{speed_tag}_{label}.input"
                path.write_text(text)
                print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
