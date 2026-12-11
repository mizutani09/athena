#!/usr/bin/env python3
"""Summarize completed short SQUID boundary probes from their raw receipts."""
import csv
import hashlib
import re
import tarfile
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
RAW = HERE / "results/raw"
OUT = HERE / "results/aggregate/midrange_probe_summary.csv"


def text_member(tar, root, name):
    try:
        member = tar.getmember(f"{root}/{name}")
    except KeyError:
        return ""
    if not member.isfile():
        raise ValueError(f"not a regular file: {member.name}")
    return tar.extractfile(member).read().decode()


def field(content, name):
    match = re.search(rf"(?:^|\s){re.escape(name)}=(\S+)", content)
    return match.group(1) if match else ""


def main():
    rows = []
    for archive in sorted(RAW.glob("midrange_probe_n*_raw.tar.gz")):
        match = re.fullmatch(r"midrange_probe_n(\d+)_(\d+)_raw\.tar\.gz", archive.name)
        if not match:
            continue
        active, jobid = map(int, match.groups())
        root = f"full76_probe_n{active}_0:{jobid}.sqd"
        with tarfile.open(archive) as tar:
            if any(m.name.startswith("/") or ".." in Path(m.name).parts or
                   m.issym() or m.islnk() for m in tar):
                raise ValueError(f"unsafe archive: {archive}")
            layout = text_member(tar, root, "layout.txt")
            manifest = text_member(tar, root, "archive_manifest.txt")
            start = text_member(tar, root, "start.txt").strip()
            end = text_member(tar, root, "end.txt").strip()
            status = text_member(tar, root, "complete.txt").strip()
            exit_status = text_member(tar, root, "exit_status.txt").strip()
            stdout = text_member(tar, root, "stdout.log")
            qstat = text_member(tar, root, "qstat_at_cancel.txt")
        allocated = int(field(layout, "allocated_nodes") or active)
        ranks = int(field(layout, "ranks"))
        placements = int(field(manifest, "placement_files"))
        performance = int(field(manifest, "performance_json_files"))
        if ranks != 76 * active or placements != ranks or status not in {"PASS", "FAIL"}:
            raise ValueError(f"invalid probe receipt: {archive}")
        if status == "FAIL" and (exit_status != "124" or performance != 0):
            raise ValueError(f"unexpected failure mode: {archive}")
        if status == "PASS" and (exit_status != "0" or performance != ranks or
                                 "Terminating on cycle limit" not in stdout):
            raise ValueError(f"invalid success receipt: {archive}")
        elapsed = (datetime.fromisoformat(end.replace(",", ".")) -
                   datetime.fromisoformat(start.replace(",", "."))).total_seconds()
        scheduler = re.search(r"^\s*Elapse\s*=\s*(\d+)S", qstat, re.M)
        rows.append({
            "jobid": jobid, "allocated_nodes": allocated, "active_nodes": active,
            "ranks": ranks, "blocks": field(layout, "blocks"),
            "status": status, "exit_status": exit_status,
            "placement_files": placements, "performance_json_files": performance,
            "stdout_bytes": len(stdout.encode()), "start_local": start,
            "end_local": end, "internal_elapsed_seconds": elapsed,
            "scheduler_elapsed_at_cancel_seconds": int(scheduler.group(1)) if scheduler else "",
            "archive": archive.name,
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        })
    if not rows:
        raise SystemExit("no midrange receipts")
    with OUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["jobid"]))
    print(f"Summarized {len(rows)} midrange probes in {OUT}")


if __name__ == "__main__":
    main()
