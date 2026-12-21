#!/usr/bin/env python3
"""Run matched Mach-2 shock inputs from one audited Athena++ binary."""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

METHODS = ("plm", "ppm3f", "wenoz", "wenomz")
ALLOWED_METHODS = METHODS + ("ppm3",)

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("pilot100", "full"), required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--ranks", type=int, default=8)
    p.add_argument("--methods", nargs="+", choices=ALLOWED_METHODS, default=METHODS)
    args = p.parse_args()
    binary = args.binary.resolve(strict=True)
    source = Path(__file__).resolve().parents[3]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD", "HEAD:src"], cwd=source, text=True).splitlines()
    binary_sha = digest(binary)
    inputs = Path(__file__).resolve().parent / "inputs"
    physical = []
    for method in args.methods:
        path = inputs / f"n256_{method}{'_pilot100' if args.mode == 'pilot100' else ''}.input"
        physical.append([line.strip() for line in path.read_text().splitlines()
                         if line.strip() and not line.strip().startswith(("problem_id", "xorder"))])
    if any(x != physical[0] for x in physical[1:]):
        raise ValueError("Physical inputs differ between methods")
    for method in args.methods:
        label = f"n256_{method}_{args.mode}"
        run = args.run_root / label
        if run.exists():
            raise FileExistsError(run)
        (run / "output").mkdir(parents=True)
        input_path = inputs / f"n256_{method}{'_pilot100' if args.mode == 'pilot100' else ''}.input"
        (run / "input.used").write_bytes(input_path.read_bytes())
        manifest = {"method": method, "mode": args.mode, "source_commit": revision[0],
                    "src_tree": revision[1], "binary_sha256": binary_sha,
                    "input_sha256": digest(run / "input.used"), "mpi_ranks": args.ranks}
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        command = ["/usr/bin/time", "-v", "-o", "resources.txt", "mpirun", "-np", str(args.ranks),
                   str(binary), "-i", "input.used", "-d", "output"]
        start = time.monotonic()
        with (run / "stdout.log").open("w") as out, (run / "stderr.log").open("w") as err:
            result = subprocess.run(command, cwd=run, stdout=out, stderr=err)
        manifest["wall_time_s"] = time.monotonic()-start
        manifest["exit_code"] = result.returncode
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        print(label, "exit", result.returncode, "wall_s", round(manifest["wall_time_s"],2), flush=True)
        if result.returncode != 0:
            raise RuntimeError(f"{label}: nonzero exit; inspect {run}")
        if "Terminating on time limit" not in (run / "stdout.log").read_text(errors="replace") and args.mode == "full":
            raise RuntimeError(f"{label}: did not reach physical time")
        (run / "complete.txt").write_text("validated process exit\n")

if __name__ == "__main__":
    main()
