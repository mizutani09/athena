#!/usr/bin/env python3
"""Rebuild SQUID baseline and A/B summaries from committed raw archives."""
import hashlib
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def run(*args, cwd=None):
    return subprocess.run([sys.executable] + [str(arg) for arg in args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout


def main():
    here = Path(__file__).resolve().parent
    results = here / "results"
    archives = sorted((results / "raw").glob("*.tar.gz"))
    weak = [archive for archive in archives
            if re.match(r"weak_n[124]_\d+_raw\.tar\.gz$", archive.name)]
    if len(weak) != 6:
        raise SystemExit("expected exactly two complete allocations at 1, 2 and 4 nodes")
    screens = {
        "numa_abba_1880862_raw.tar.gz": ("numa_abba_0:1880862.sqd", "squid_numa_abba_1880862"),
        "tol_small_1880861_raw.tar.gz": ("tol_small_validate_0:1880861.sqd", "squid_tol_small_1880861"),
        "wor227_tol_abba_n2_1880863_raw.tar.gz": ("wor227_tol_abba_n2_0:1880863.sqd", "squid_tol_abba_n2_1880863"),
    }
    if not all((results / "raw" / name).exists() for name in screens):
        raise SystemExit("missing A/B screen archive")
    summaries = []
    with tempfile.TemporaryDirectory(prefix="wor229_rebuild_") as temporary:
        stage = Path(temporary)
        for archive in weak + [results / "raw" / name for name in screens]:
            with tarfile.open(archive, "r:gz") as tar:
                members = tar.getmembers()
                if any(Path(member.name).is_absolute() or ".." in Path(member.name).parts
                       for member in members):
                    raise ValueError("unsafe archive path: " + str(archive))
                roots = {Path(member.name).parts[0] for member in members}
                if len(roots) != 1:
                    raise ValueError("unexpected archive roots: " + str(archive))
                root = next(iter(roots))
                tar.extractall(stage)
            if archive in weak:
                match = re.fullmatch(r"weak_n([124])_0:(\d+)\.sqd", root)
                if not match:
                    raise ValueError("unexpected job root: " + root)
                target = results / ("squid_weak_n{}_{}".format(*match.groups())) / "summary.csv"
            else:
                expected_root, directory = screens[archive.name]
                if root != expected_root:
                    raise ValueError("unexpected job root: " + root)
                target = results / directory / "summary.csv"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(run(here / "summarize_runs.py", root, cwd=stage))
            if archive in weak:
                summaries.append(target)
        aggregate = results / "aggregate"
        run(here / "analyze_weak.py", *summaries, "--output-dir", aggregate)
        run(here / "compare_weak_platforms.py", "--squid-summary",
            aggregate / "weak_summary.csv", "--xd-reference",
            results / "xd_weak_reference_90step.csv", "--output-dir", aggregate)
        run(here / "inventory_jobs.py", *archives, "--output",
            aggregate / "job_inventory.csv")
        if any(archive.name.startswith("full76_n") for archive in archives):
            run(here / "summarize_full76.py")
            run(here / "plot_full76.py")
        if any(archive.name.startswith("midrange_probe_n") for archive in archives):
            run(here / "summarize_midrange.py")
    (results / "raw" / "SHA256SUMS").write_text("".join(
        "{}  {}\n".format(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
        for path in archives
    ))
    print("Regenerated {} weak and {} A/B summaries, full76 series, inventory, CSVs and figures in {}".format(
        len(summaries), len(screens), aggregate))


if __name__ == "__main__":
    main()
