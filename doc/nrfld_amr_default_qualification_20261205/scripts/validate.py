#!/usr/bin/env python3
"""Verify the staged run evidence against the recorded SHA-256 manifest."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
manifest = json.loads((base / "manifest.json").read_text())
for name, expected in manifest.items():
    path = base / name
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch: {name}: {actual} != {expected}")
print(f"Verified {len(manifest)} archived files")
