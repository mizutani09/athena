#!/usr/bin/env python3
"""Rerun fixed streaming cases with read-only every-step flux/energy diagnostics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", nargs="+", default=["d20", "d10", "d1", "d0p1"])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    source_names = {"d20": "streaming_diag_n128_d20",
                    "d10": "streaming_diag_n128_d10",
                    "d1": "streaming_diag_n128_d1",
                    "d0p1": "streaming_diag_c10_retry"}
    records = []
    for case in a.cases:
        original = a.source_root / source_names[case] / "input.used"
        source = original.read_text()
        if "stage_diagnostics = true" not in source:
            raise RuntimeError("diagnostic source input missing")
        lines = ["stage_diagnostic_start = 0" if line.startswith(
            "stage_diagnostic_start = ") else line for line in source.splitlines()]
        if not any(line == "stage_diagnostic_start = 0" for line in lines):
            raise RuntimeError("diagnostic start not found")
        directory = a.out / case
        output = directory / "output"
        directory.mkdir()
        output.mkdir()
        inp = directory / "input.used"
        inp.write_text("\n".join(lines) + "\n")
        cmd = [str(a.binary.resolve()), "-i", str(inp.resolve()), "-d", str(output.resolve())]
        env = os.environ.copy()
        for key in list(env):
            if key.startswith("ATHENA_NRFLD_"):
                env.pop(key)
        env["ATHENA_NRFLD_ENERGY_LEDGER"] = "1"
        env["ATHENA_NRFLD_INTERFACE_LEDGER"] = "1"
        with (directory / "run.log").open("w") as f:
            proc = subprocess.run(cmd, cwd=directory, env=env,
                                  stdout=f, stderr=subprocess.STDOUT, check=False)
        record = {"case": case, "returncode": proc.returncode,
                  "command": cmd, "diagnostic_binary_sha256": sha(a.binary),
                  "input_sha256": sha(inp),
                  "diagnostic_environment": {
                      "ATHENA_NRFLD_ENERGY_LEDGER": "1",
                      "ATHENA_NRFLD_INTERFACE_LEDGER": "1"},
                  "source_input": str(original),
                  "source_input_sha256": sha(original)}
        records.append(record)
        (a.out / "run_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
        print(case, proc.returncode, flush=True)
        if proc.returncode:
            raise RuntimeError(f"{case} failed: {directory / 'run.log'}")


if __name__ == "__main__":
    main()
