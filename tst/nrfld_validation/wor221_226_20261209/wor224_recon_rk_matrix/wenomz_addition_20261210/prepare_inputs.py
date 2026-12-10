#!/usr/bin/env python3
"""Create matched WENO-MZ pulse inputs by changing only xorder and problem_id."""
from pathlib import Path
import hashlib

HERE = Path(__file__).resolve().parent
MATRIX = HERE.parent


def main() -> None:
    for family in ("pilot", "full"):
        out = HERE / "inputs" / family
        out.mkdir(parents=True, exist_ok=True)
        for frame in ("static", "moving"):
            for rk in ("rk2", "rk3"):
                label = f"{frame}_wenoz_{rk}"
                source = MATRIX / f"inputs_{family}" / f"{label}.input"
                data = source.read_text()
                old_id = f"wor224_matrix_{label}"
                new_id = old_id.replace("wenoz", "wenomz")
                if data.count(old_id) != 1 or data.count("xorder = wenoz\n") != 1:
                    raise ValueError(source)
                data = data.replace(old_id, new_id).replace(
                    "xorder = wenoz\n", "xorder = wenomz\n")
                target = out / f"{frame}_wenomz_{rk}.input"
                if target.exists() and target.read_text() != data:
                    raise FileExistsError(target)
                target.write_text(data)
                print(target, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
