#!/usr/bin/env python3
"""Extract allocation provenance from committed raw SQUID job archives."""
import argparse
import csv
import re
import tarfile
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for archive in args.archives:
        if not archive.name.startswith("weak_n"):
            continue
        with tarfile.open(archive, "r:gz") as tar:
            names = {member.name: member for member in tar.getmembers() if member.isfile()}
            roots = sorted({name.split("/")[0] for name in names})
            if len(roots) != 1:
                raise ValueError("unexpected archive roots: " + str(archive))
            root = roots[0]

            def read(name):
                member = names.get(root + "/" + name)
                return tar.extractfile(member).read().decode() if member else None

            nodefile = read("nodefile.txt") or ""
            hosts = nodefile.splitlines()
            starts = read("start.txt")
            ends = read("end.txt") or read("end_verified.txt")
            if ends is None:
                run_ends = [tar.extractfile(member).read().decode()
                            for name, member in names.items() if name.endswith("/end.txt")]
                ends = max(run_ends) if run_ends else None
            start = starts.strip() if starts else ""
            end = ends.strip() if ends else ""
            elapsed = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() \
                if start and end else None
            placement = []
            for name, member in names.items():
                if re.search(r"/hd_r0/placement_[^/]+\.txt$", name):
                    text = tar.extractfile(member).read().decode()
                    match = re.search(r"host=(\S+)", text)
                    if match:
                        placement.append(match.group(1))
            counts = {host: placement.count(host) for host in sorted(set(placement))}
            status = "complete" if read("complete.txt") else (
                "independently_verified" if read("complete_verified.txt") else
                "canceled_invalid_placement"
            )
            rows.append({
                "job": root,
                "status": status,
                "start_local": start,
                "end_local": end,
                "elapsed_seconds": elapsed,
                "allocated_nodes": len(hosts),
                "hosts": ";".join(hosts),
                "observed_ranks_by_host": ";".join(
                    "{}:{}".format(host, count) for host, count in counts.items()),
                "core_request_per_node": 76,
                "scheduler_class": "SQUID normal shared class",
                "other_node_activity": "not independently measured; all 76 physical cores requested",
                "compiler_mpi_modules": "BaseCPU/2025;hdf5/1.12.3.mpi;IntelMPI",
                "archive": archive.name,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["job"]))


if __name__ == "__main__":
    main()
