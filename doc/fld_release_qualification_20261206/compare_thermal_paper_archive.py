#!/usr/bin/env python3
"""Compare final-source thermal-wave full fields with the older paper diagnostic."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matched_root", type=Path)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    paper = Path(__file__).resolve().parents[1] / "fld_paper_verification_20261205" / "hdf"
    cases = {}
    for name in ("uniform64", "amr32"):
        snapshots = {}
        for index in (0, 1):
            old = paper / f"thermal_{name}_{index:05d}.athdf.gz"
            run_output = args.matched_root / "matched" / f"{name}_final" / "output"
            field_directory = run_output if run_output.is_dir() else args.matched_root / f"{name}_final"
            new = field_directory / f"{name}_final.full3d.{index:05d}.athdf"
            datasets = {}
            with h5py.File(io.BytesIO(gzip.decompress(old.read_bytes()))) as a, h5py.File(new) as b:
                for key in sorted(set(a) | set(b)):
                    if key not in a or key not in b:
                        datasets[key] = {"present_in_both": False, "equal": False}
                        continue
                    x, y = a[key][()], b[key][()]
                    equal = x.shape == y.shape and np.array_equal(x, y)
                    datasets[key] = {"present_in_both": True,
                                     "shape_old": list(x.shape),
                                     "shape_new": list(y.shape),
                                     "equal": bool(equal),
                                     "max_abs_difference": (float(np.max(np.abs(x-y)))
                                                            if x.shape == y.shape else None)}
            snapshots[f"{index:05d}"] = {"paper_gzip_sha256": sha256(old),
                                      "matched_hdf_sha256": sha256(new),
                                      "datasets": datasets,
                                      "all_datasets_equal": all(z["equal"] for z in datasets.values())}
        cases[name] = snapshots
    result = {"cases": cases,
              "all_datasets_equal": all(v["all_datasets_equal"]
                                        for snapshots in cases.values() for v in snapshots.values())}
    args.result.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"all_datasets_equal": result["all_datasets_equal"],
                      "snapshots": {name: {k: v["all_datasets_equal"] for k, v in s.items()}
                                    for name, s in cases.items()}}, indent=2))


if __name__ == "__main__":
    main()
