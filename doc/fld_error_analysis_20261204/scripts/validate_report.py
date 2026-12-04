#!/usr/bin/env python3
"""Check local report artifact hashes, links, and frozen source-tree identity."""
import hashlib
import json
import re
import subprocess
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    repo = root.parents[1]
    manifest = json.loads((root / "manifest.json").read_text())
    checked = 0
    failures = []
    for section, metadata in manifest.items():
        if not isinstance(metadata, dict):
            continue
        for relative, expected in metadata.get("artifact_hashes", {}).items():
            path = root / relative
            checked += 1
            if not path.is_file():
                failures.append(f"missing artifact: {section}: {relative}")
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                failures.append(f"hash mismatch: {section}: {relative}")
    for target in re.findall(r"\]\(([^)]+)\)", (root / "README.md").read_text()):
        if target.startswith(("http:", "https:", "#")):
            continue
        path = (root / target.split("#")[0]).resolve()
        if not path.exists():
            failures.append(f"broken report link: {target}")
    source_tree = subprocess.check_output(["git", "rev-parse", "HEAD:src"], cwd=repo, text=True).strip()
    expected_tree = "746a47b858197419a21ad9662da3c6f3a92b5487"
    if source_tree != expected_tree:
        failures.append(f"source tree changed: {source_tree}")
    result = {"checked_artifact_hashes": checked, "source_tree": source_tree,
              "failure_count": len(failures), "failures": failures}
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
