#!/usr/bin/env python3
"""Summarize the isolated FLD-disabled AMR/restart candidate/upstream runs."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vis/python"))
import athena_read  # noqa: E402


def latest_vtks(run):
    matches = []
    for path in run.glob("*.vtk"):
        match = re.search(r"block(\d+)\.out2\.(\d+)\.vtk$", path.name)
        if match:
            matches.append((int(match.group(2)), int(match.group(1)), path))
    latest = max(item[0] for item in matches)
    return {block: path for index, block, path in matches if index == latest}


def history(run):
    rows = np.loadtxt(run / "LinWave.hst")
    unique = {}
    for row in rows:
        unique[row[0]] = row
    return np.array(list(unique.values()))


def compare_vtks(left, right):
    left_paths, right_paths = latest_vtks(left), latest_vtks(right)
    common = set(left_paths) & set(right_paths)
    result = {
        "left_blocks": len(left_paths),
        "right_blocks": len(right_paths),
        "matching_block_ids": len(common),
        "byte_identical_blocks": 0,
        "max_relative_to_left_field_scale": {},
        "max_absolute": {},
        "finite": True,
        "same_coordinates": True,
    }
    field_scale, max_absolute = {}, {}
    for block in sorted(common):
        a, b = left_paths[block], right_paths[block]
        if hashlib.sha256(a.read_bytes()).digest() == hashlib.sha256(b.read_bytes()).digest():
            result["byte_identical_blocks"] += 1
        xa, ya, za, va = athena_read.vtk(str(a))
        xb, yb, zb, vb = athena_read.vtk(str(b))
        result["same_coordinates"] &= all(np.array_equal(u, v) for u, v in ((xa, xb), (ya, yb), (za, zb)))
        if va.keys() != vb.keys():
            raise ValueError("Field sets differ")
        for name in va:
            if va[name].shape != vb[name].shape:
                raise ValueError("Field shape differs")
            result["finite"] &= bool(np.isfinite(va[name]).all() and np.isfinite(vb[name]).all())
            field_scale[name] = max(field_scale.get(name, 0.0), float(np.abs(va[name]).max()))
            max_absolute[name] = max(max_absolute.get(name, 0.0), float(np.abs(va[name] - vb[name]).max()))
    result["max_absolute"] = max_absolute
    result["max_relative_to_left_field_scale"] = {
        name: value / field_scale[name] if field_scale[name] else 0.0
        for name, value in max_absolute.items()
    }
    return result


def main():
    root = Path(sys.argv[1])
    candidate, upstream = root / "candidate", root / "upstream"
    answer = {"roles": {}}
    for name, directory in (("candidate", candidate), ("upstream", upstream)):
        continuous, split = directory / "continuous", directory / "split"
        hc, hs = history(continuous), history(split)
        answer["roles"][name] = {
            "restart_vs_continuous": compare_vtks(continuous, split),
            "history_shape_continuous": list(hc.shape),
            "history_shape_split_after_dedup": list(hs.shape),
            "history_equal_after_dedup": bool(np.array_equal(hc, hs)),
            "history_max_absolute_after_dedup": float(np.abs(hc - hs).max()) if hc.shape == hs.shape else None,
        }
    answer["candidate_vs_upstream"] = compare_vtks(upstream / "continuous", candidate / "continuous")
    hu, hc = history(upstream / "continuous"), history(candidate / "continuous")
    answer["candidate_vs_upstream_history_equal"] = bool(np.array_equal(hu, hc))
    answer["candidate_vs_upstream_history_max_absolute"] = float(np.abs(hu - hc).max()) if hu.shape == hc.shape else None
    path = root / "comparison.json"
    path.write_text(json.dumps(answer, indent=2, sort_keys=True) + "\n")
    print(path)


if __name__ == "__main__":
    main()
