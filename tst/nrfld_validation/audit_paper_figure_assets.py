#!/usr/bin/env python3
"""Inventory exactly the figure PDFs selected by a manuscript TeX snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manuscript", type=Path,
                        help="Root of an author manuscript checkout")
    parser.add_argument("--tex", default="sample701.tex")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.manuscript.resolve()
    tex = root / args.tex
    provenance = root / "figs/wor107/SOURCE_SHA256.json"
    hashes = json.loads(provenance.read_text()) if provenance.exists() else {}
    # Drop TeX comment lines before finding selected figures.
    source = "\n".join(line.split("%", 1)[0]
                       for line in tex.read_text().splitlines())
    names = re.findall(
        r"\\(?:includegraphics(?:\[[^]]*\])?|plotone)\{([^}]+)\}", source)
    figures = []
    for name in names:
        path = root / name
        stem = Path(name).stem
        sources = hashes.get(stem)
        figures.append({
            "path": name,
            "exists": path.is_file(),
            "sha256": sha256(path) if path.is_file() else None,
            "source_file_receipts": sources,
            "source_receipt_count": len(sources) if sources else 0,
            "needs_execution_source_and_binary_receipt": True,
        })
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    result = {"manuscript_commit": commit.stdout.strip() if commit.returncode == 0 else None,
              "tex": args.tex,
              "tex_sha256": sha256(tex), "figures": figures}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("figures", len(figures), "missing", sum(not x["exists"] for x in figures),
          "without_data_receipts", sum(not x["source_file_receipts"] for x in figures))


if __name__ == "__main__":
    main()
