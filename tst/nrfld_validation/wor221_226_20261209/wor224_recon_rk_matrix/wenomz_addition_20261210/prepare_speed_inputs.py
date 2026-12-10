#!/usr/bin/env python3
"""Create only the missing RK2 WENO-MZ moving-speed inputs."""
from pathlib import Path
import hashlib

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "inputs/full/moving_wenomz_rk2.input"
OUT = HERE / "speed_inputs"

def main() -> None:
    OUT.mkdir(exist_ok=True)
    original = SOURCE.read_text()
    for tag, speed in (("v4", "4.0e6"), ("v8", "8.0e6")):
        if original.count("v0 = 1.0e6\n") != 1:
            raise ValueError("Unexpected source velocity")
        old = "wor224_matrix_moving_wenomz_rk2"
        if original.count(old) != 1:
            raise ValueError("Unexpected source ID")
        data = original.replace("v0 = 1.0e6\n", f"v0 = {speed}\n")
        data = data.replace(old, f"wor224_speed_{tag}_wenomz_rk2")
        path = OUT / f"{tag}_moving_wenomz_rk2.input"
        if path.exists() and path.read_text() != data:
            raise FileExistsError(path)
        path.write_text(data)
        print(path, hashlib.sha256(path.read_bytes()).hexdigest())

if __name__ == "__main__":
    main()
