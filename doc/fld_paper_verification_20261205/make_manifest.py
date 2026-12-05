#!/usr/bin/env python3
"""Record hashes for the portable paper verification package."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = {str(p.relative_to(ROOT)): sha(p) for p in sorted(ROOT.rglob("*"))
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "publication_base_commit": "07a56f059cef8e60bbd9589ed574e3636e6fc353",
        "publication_src_tree": "746a47b858197419a21ad9662da3c6f3a92b5487",
        "source_dist_commit": "a1f1e1c7dd16e3fa21099e3a3789e8f461e385ac",
        "readme": "README.md", "files_sha256": files,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(len(files), "files hashed")


if __name__ == "__main__": main()
