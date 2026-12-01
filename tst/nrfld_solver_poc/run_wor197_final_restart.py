#!/usr/bin/env python3
"""Check split restart against a completed small 3D static/adaptive AMR run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from wor199_restart_compare import final_field, scaled_difference


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("amr_static_3d", "amr_adaptive_3d"), required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--direct-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    binary = args.binary.resolve()
    root = args.root.resolve()
    final_cycle = 4 if args.case == "amr_static_3d" else 6
    split_cycle = final_cycle // 2
    rows = []
    for method in ("native", "lis"):
        folder = root / args.case / method
        folder.mkdir(parents=True, exist_ok=False)
        output = folder / "output"
        output.mkdir()
        source = args.input.read_text()
        if method == "lis":
            source = source.replace("linear_solver = fgmres", "linear_solver = lis_user", 1)
            if args.case == "amr_adaptive_3d":
                source = re.sub(r"(?m)^lis_allow_adaptive_amr\s*=.*$",
                                "lis_allow_adaptive_amr = true", source)
        source += "\n<output3>\nfile_type = rst\nid = restart\ndcycle = " + str(split_cycle) + "\n"
        inp = folder / "input.used"
        inp.write_text(source)
        commands = [
            ["mpirun", "--bind-to", "core", "-np", str(args.ranks),
             str(binary), "-i", str(inp), "-d", str(output),
             f"time/nlim={split_cycle}", f"output2/dcycle={split_cycle}"],
        ]
        for stage, command in enumerate(commands):
            with (folder / f"stage{stage}.log").open("w") as stream:
                result = subprocess.run(command, cwd=binary.parent.parent,
                                        stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=args.timeout)
            if result.returncode:
                raise RuntimeError(f"{method} stage {stage} failed ({result.returncode})")
        checkpoints = sorted(output.glob("*.final.rst"))
        if len(checkpoints) != 1:
            raise RuntimeError(f"Expected one final restart, found {checkpoints}")
        checkpoint_sha256 = sha(checkpoints[0])
        command = ["mpirun", "--bind-to", "core", "-np", str(args.ranks),
                   str(binary), "-r", str(checkpoints[0]), "-d", str(output),
                   f"time/nlim={final_cycle}", f"output2/dcycle={final_cycle}"]
        with (folder / "stage1.log").open("w") as stream:
            result = subprocess.run(command, cwd=binary.parent.parent,
                                    stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=args.timeout)
        if result.returncode:
            raise RuntimeError(f"{method} stage 1 failed ({result.returncode})")
        direct = final_field(args.direct_root / args.case / method / "output")
        resumed = final_field(output)
        topology_equal = bool(np.array_equal(direct[1], resumed[1])
                              and np.array_equal(direct[2], resumed[2]))
        difference = scaled_difference(direct[3], resumed[3]) if topology_equal else None
        row = {"case": args.case, "method": method, "ranks": args.ranks,
               "split_cycle": split_cycle, "final_cycle": final_cycle,
               "binary_sha256": sha(binary), "input_sha256": sha(inp),
               "checkpoint_sha256": checkpoint_sha256,
               "topology_equal": topology_equal,
               "field_scaled_diff_vs_direct": difference,
               "time_diff": abs(direct[0] - resumed[0]),
               "leaf_blocks": len(resumed[1]),
               "passed": bool(topology_equal and difference is not None
                              and difference <= 1e-8
                              and abs(direct[0] - resumed[0]) <= 1e-12)}
        (folder / "comparison.json").write_text(json.dumps(row, indent=2)+"\n")
        rows.append(row)
    (root / args.case / "comparison.json").write_text(json.dumps(rows, indent=2)+"\n")
    print(json.dumps(rows, indent=2))
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
