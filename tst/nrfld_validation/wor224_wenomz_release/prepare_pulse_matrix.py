#!/usr/bin/env python3
"""Materialize matched WOR-224 RK2 pulse inputs for one source and binary."""

import argparse
import re
from pathlib import Path


METHODS = {"plm": "2", "ppm3f": "3f", "wenoz": "wenoz", "wenomz": "wenomz"}
SPEEDS = {"v1": 1.0e6, "v4": 4.0e6, "v8": 8.0e6}
HERE = Path(__file__).resolve().parent
TEMPLATE_DIR = (HERE.parent / "wor221_226_20261209" / "wor224_recon_rk_matrix"
                / "wenomz_addition_20261210" / "inputs" / "full")


def replace(text, key, value):
    pattern = rf"(?m)^({re.escape(key)}\s*=\s*)[^\n#]+"
    result, count = re.subn(pattern, lambda match: match.group(1) + str(value), text)
    if count != 1:
        raise ValueError(f"expected exactly one {key}, got {count}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    static = (TEMPLATE_DIR / "static_wenomz_rk2.input").read_text()
    moving = (TEMPLATE_DIR / "moving_wenomz_rk2.input").read_text()
    for method, xorder in METHODS.items():
        label = f"static_{method}"
        data = replace(replace(replace(static, "problem_id", f"wor224_{label}"),
                               "xorder", xorder), "v0", "0.0")
        (args.output / f"{label}.input").write_text(data)
        for tag, speed in SPEEDS.items():
            label = f"{tag}_moving_{method}"
            data = replace(replace(replace(moving, "problem_id", f"wor224_{label}"),
                                   "xorder", xorder), "v0", f"{speed:.1e}")
            (args.output / f"{label}.input").write_text(data)


if __name__ == "__main__":
    main()
