#!/usr/bin/env python3
"""Recompute the matched first-step table-EOS arithmetic comparison."""
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = 2.0e-8
INPUT_SHA = "d4bac7961aa7070c92f712f33c3e9f2354f65420397c716de9f66dab2b5cdc4a"
EXPECTED_BINARY = {
    "baseline": "e73d74ad9860ddb06ebb6e1cb6af608497c986a45e232bae01ed3d08e48143ee",
    "extended": "e73d74ad9860ddb06ebb6e1cb6af608497c986a45e232bae01ed3d08e48143ee",
    "split": "e73d74ad9860ddb06ebb6e1cb6af608497c986a45e232bae01ed3d08e48143ee",
    "fma_axpy": "56a260dbfb832646659a15abe78056de8249a6c04810b9a6018ddb3e941ef070",
    "fma_xonly": "3714d5ea53c4509b0a9cb419105118e94640366fbee0bcbc91cb26557262728e",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric(line, name):
    match = re.search(r"(?:^|\s)" + re.escape(name) + r"=([^\s]+)", line)
    if not match:
        raise ValueError(f"missing {name}: {line}")
    return float(match.group(1))


def main():
    if sha(ROOT / "input.used") != INPUT_SHA:
        raise ValueError("effective input checksum changed")
    records = []
    for name in ("baseline", "fma_xonly", "fma_axpy", "extended", "split"):
        log_path = ROOT / "artifacts" / name / "run.log.gz"
        recorded_binary = (ROOT / "artifacts" / name / "binary.sha256").read_text().split()[0]
        if recorded_binary != EXPECTED_BINARY[name]:
            raise ValueError(f"{name}: binary checksum changed")
        lines = gzip.open(log_path, "rt").read().splitlines()
        solves = [line for line in lines if line.startswith("[LINEAR_FGMRES] ")]
        if len(solves) != 2:
            raise ValueError(f"{name}: expected two linear solves, got {len(solves)}")
        split_lines = [line for line in lines if line.startswith("[WOR92_SPLIT] ")]
        stored = metric(solves[-1], "relative_residual")
        rec = {
            "case": name,
            "iterations": int(metric(solves[-1], "iterations")),
            "reported_relative_residual": stored,
            "target": TARGET,
            "log_sha256": sha(log_path),
        }
        if name == "split":
            if len(split_lines) != 2:
                raise ValueError("split: missing correction diagnostics")
            rec["stored_double_relative_residual"] = metric(
                split_lines[-1], "stored_double_relative_residual")
            rec["low_relative_norm"] = metric(split_lines[-1], "low_relative_norm")
            rec["low_operator_relative_norm"] = metric(
                split_lines[-1], "low_operator_relative_norm")
            rec["stored_passes_strict_target"] = (
                rec["stored_double_relative_residual"] <= TARGET
            )
            if rec["stored_passes_strict_target"]:
                raise ValueError("split conclusion changed: stored double now passes")
        else:
            rec["stored_double_relative_residual"] = stored
            rec["stored_passes_strict_target"] = stored <= TARGET
        records.append(rec)

    (ROOT / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    with (ROOT / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "case", "iterations", "reported_relative_residual",
            "stored_double_relative_residual", "target", "stored_passes_strict_target",
            "low_relative_norm", "low_operator_relative_norm", "log_sha256"),
            lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = ["double", "FMA update", "FMA all AXPY", "extended sum",
              "split: internal", "split: stored"]
    values = [records[0]["stored_double_relative_residual"],
              records[1]["stored_double_relative_residual"],
              records[2]["stored_double_relative_residual"],
              records[3]["stored_double_relative_residual"],
              records[4]["reported_relative_residual"],
              records[4]["stored_double_relative_residual"]]
    colors = ["#b44b42", "#c76a46", "#c76a46", "#e4a64b",
              "#448b76", "#b44b42"]
    ax.bar(labels, [v * 1.0e8 for v in values], color=colors)
    ax.axhline(TARGET * 1.0e8, color="black", linestyle="--", linewidth=1,
               label="strict target")
    ax.set_ylabel("relative residual (×10⁻⁸)")
    ax.set_ylim(0, 5.5)
    ax.legend(frameon=False)
    ax.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    fig.savefig(ROOT / "comparison.png", dpi=160)


if __name__ == "__main__":
    main()
