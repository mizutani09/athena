#!/usr/bin/env python3
"""Read fixed-build Athena restart MeshBlock levels without loading cell data."""
import argparse
import collections
import ctypes
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "utils"))
from read_athena_restart_metadata import (  # noqa: E402
    RegionSizeDouble, read_metadata)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("restart", type=Path)
    args = parser.parse_args()
    data = read_metadata(args.restart)
    n = data["meshblocks"]
    # Header after the parameter dump: two ints, RegionSize, two Reals,
    # cycle int and per-MeshBlock byte count. Fixed double-precision build.
    list_start = (data["parameter_bytes"] + 8 +
                  ctypes.sizeof(RegionSizeDouble) + 16 + 4 + 8)
    entry_bytes = 40  # LogicalLocation(32) + cost double(8), native ABI
    user_bytes = (data["file_size"] - list_start - n * entry_bytes -
                  n * data["meshblock_data_bytes"])
    if user_bytes < 0:
        raise ValueError("restart file shorter than expected")
    with args.restart.open("rb") as stream:
        stream.seek(list_start + user_bytes)
        raw = stream.read(n * entry_bytes)
    if len(raw) != n * entry_bytes:
        raise ValueError("truncated MeshBlock ID list")
    levels = collections.Counter(
        struct.unpack_from("=i", raw, j * entry_bytes + 24)[0]
        for j in range(n))
    if min(levels) < data["root_level"] or max(levels) > data["root_level"] + 8:
        raise ValueError(f"unexpected restart levels: {levels}")
    relative = {level - data["root_level"]: count
                for level, count in sorted(levels.items())}
    print(json.dumps({"restart": str(args.restart), "cycle": data["cycle"],
                      "time": data["time"], "dt": data["dt"],
                      "root_grid": data["root_grid"], "meshblocks": n,
                      "user_mesh_data_bytes": user_bytes,
                      "relative_level_counts": relative}, indent=2))


if __name__ == "__main__":
    main()
