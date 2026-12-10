#!/usr/bin/env python3
"""Generate only the missing xorder=2/RK3 pulse inputs from matched RK3 inputs."""
from __future__ import annotations

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
MATRIX = HERE.parent
OUTPUT = HERE / "inputs"


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    for frame in ("static", "moving"):
        source = MATRIX / "inputs_full" / f"{frame}_3_rk3.input"
        text = source.read_text()
        old_name = f"wor224_matrix_{frame}_3_rk3"
        new_name = f"wor224_matrix_{frame}_2_rk3"
        if text.count(old_name) != 1 or text.count("xorder = 3\n") != 1:
            raise ValueError(f"Unexpected baseline format: {source}")
        text = text.replace(old_name, new_name).replace("xorder = 3\n",
                                                      "xorder = 2\n")
        target = OUTPUT / f"{frame}_2_rk3.input"
        if target.exists() and target.read_text() != text:
            raise FileExistsError(f"Refusing to overwrite altered {target}")
        target.write_text(text)
        print(target, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
