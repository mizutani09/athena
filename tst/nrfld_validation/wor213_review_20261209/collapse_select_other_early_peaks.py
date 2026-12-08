#!/usr/bin/env python3
"""Select six accepted gate/EOS-edge HDF peaks from alternate early archives."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


CASES = {
    2405: ("gate_job_355064", "gate_job_355064/output/c2400_hybrid_gate.hst"),
    20900: ("eos_edge_chain", "eos_edge_chain/output/collapse_to_eos_edge.hst"),
    21000: ("eos_edge_chain", "eos_edge_chain/output/collapse_to_eos_edge.hst"),
    21100: ("eos_edge_nrghost_chain",
            "eos_edge_nrghost_chain/output/collapse_to_eos_edge.hst"),
    21200: ("eos_edge_nrghost_chain",
            "eos_edge_nrghost_chain/output/collapse_to_eos_edge.hst"),
    21300: ("eos_edge_nrghost_chain",
            "eos_edge_nrghost_chain/output/collapse_to_eos_edge.hst"),
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--peaks", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.audit.exists():
        raise FileExistsError("output already exists")
    with args.peaks.open() as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames
        rows = list(reader)
    assert names and len(rows) >= 20
    selected = []
    errors = []
    time_errors = []
    source_hashes = {}
    for cycle, (job, rel_hst) in CASES.items():
        candidates = [row for row in rows if int(row["cycle"]) == cycle
                      and job in Path(row["source_file"]).parts]
        if not candidates:
            raise ValueError(f"no HDF in {job} at cycle {cycle}")
        row = candidates[0]
        for duplicate in candidates[1:]:
            if any(duplicate[key] != row[key] for key in names
                   if key != "source_file"):
                raise ValueError(f"different HDF states in {job} at cycle {cycle}")
        path = args.receipts / rel_hst
        source_hashes[rel_hst] = sha256(path)
        history = np.loadtxt(path)
        time = float(row["time_code"])
        nearby = history[np.abs(history[:, 0] - time) <= 1.5e-4]
        if not len(nearby):
            raise ValueError(f"no HST time match at cycle {cycle}")
        rho = float(row["rho_max_g_cm3"])
        temp = float(row["Tmax_K"])
        difference = np.maximum(np.abs(nearby[:, 15] / rho - 1),
                                np.abs(nearby[:, 19] / temp - 1))
        best = int(np.argmin(difference))
        if difference[best] >= 1e-6:
            raise ValueError(f"HDF/HST peak mismatch at cycle {cycle}")
        errors.append(float(difference[best]))
        time_errors.append(abs(float(nearby[best, 0]) - time))
        if cycle == 2405:
            status = (args.receipts / "gate_job_355064/status.txt").read_text()
            if "PASS" not in status or "cycle=2405" not in status:
                raise ValueError("initial gate did not pass")
        else:
            progress = args.receipts / job / "progress.csv"
            stages = list(csv.DictReader(progress.open()))
            accepted = [stage for stage in stages
                        if int(stage["start_cycle"]) <= cycle <=
                        int(stage["end_cycle"]) and
                        int(stage["exit_code"]) == 0 and
                        stage["reason"] in ("CONTINUE", "TARGET_EOS_EDGE")]
            if not accepted:
                raise ValueError(f"no accepted segment for cycle {cycle}")
            source_hashes[str(progress.relative_to(args.receipts))] = sha256(progress)
        selected.append(row)
    selected.sort(key=lambda row: int(row["cycle"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    audit = {
        "raw_hdf_rows": len(rows), "selected_cycles": list(CASES),
        "excluded_diagnostic_or_duplicate_rows": len(rows) - len(selected),
        "worst_HDF_HST_relative_peak_error": max(errors),
        "worst_HDF_HST_time_error_code": max(time_errors),
        "source_receipt_shas": source_hashes,
        "raw_peaks_sha256": sha256(args.peaks),
    }
    args.audit.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
