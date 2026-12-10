#!/usr/bin/env python3
"""Run the 16 matched WOR-224 inputs with one unchanged binary."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_one(binary, input_path, output, ranks):
    label = input_path.stem
    target = output / label
    target.mkdir(parents=True, exist_ok=False)
    used = target / "input.used"
    used.write_bytes(input_path.read_bytes())
    command = ["/usr/bin/time", "-v", "-o", str(target / "resources.txt"),
               "mpirun", "-np", str(ranks), str(binary), "-i", str(used),
               "-d", str(target / "output")]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    with (target / "stdout.log").open("wb") as stdout, (target / "stderr.log").open("wb") as stderr:
        completed = subprocess.run(command, stdout=stdout, stderr=stderr, env=env)
    log = (target / "stdout.log").read_text(errors="replace")
    record = {"case": label, "returncode": completed.returncode,
              "binary_sha256": sha256(binary), "input_sha256": sha256(used),
              "command": command, "reached_time_limit": "Terminating on time limit" in log,
              "fatal": "FATAL ERROR" in log}
    (target / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    if completed.returncode or record["fatal"] or not record["reached_time_limit"]:
        raise RuntimeError(f"{label}: incomplete or failed; see {target}")
    (target / "complete.txt").write_text("reached configured physical time\n")
    return label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    binary = args.binary.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = sorted(args.inputs.glob("*.input"))
    if len(inputs) != 16:
        raise ValueError(f"expected 16 inputs, found {len(inputs)}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, binary, case, args.output, args.ranks) for case in inputs]
        for future in concurrent.futures.as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
