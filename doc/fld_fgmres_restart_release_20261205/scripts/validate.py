#!/usr/bin/env python3
"""Verify archived inputs, logs, binaries and fields against the hash manifest."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
manifest = json.loads((base / "manifest.json").read_text())
for name, expected in manifest.items():
    path = base / name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise SystemExit(f"SHA-256 mismatch: {name}: {digest} != {expected}")
postmerge = json.loads((base / "postmerge/result.json").read_text())
for name, record in postmerge["cases"].items():
    for filename, key in (("input.used", "input_sha256"),
                          ("run.log.gz", "log_gz_sha256")):
        path = base / "postmerge" / name / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record[key]:
            raise SystemExit(f"SHA-256 mismatch: {path}: {digest} != {record[key]}")
print(f"Verified {len(manifest) + 4} archived files")
