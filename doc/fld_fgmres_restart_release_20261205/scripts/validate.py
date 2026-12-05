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
print(f"Verified {len(manifest)} archived files")
