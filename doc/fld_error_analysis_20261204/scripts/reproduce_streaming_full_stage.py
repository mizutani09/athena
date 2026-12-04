#!/usr/bin/env python3
"""Rerun the seven archived streaming controls using paths in the saved JSON."""
import argparse
import json
from pathlib import Path

from streaming_full_stage_control import evaluate
from plot_streaming_lag_decomposition import main as plot_main


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=Path(__file__).resolve().parents[1])
    args = p.parse_args()
    report = args.report
    for saved in sorted(report.glob("streaming_full_stage_n*.json")):
        d = json.loads(saved.read_text())
        evaluate(Path(d["case"]), report, d.get("dt_divisor", 20), d.get("dt_override_s"))
    plot_main(report)


if __name__ == "__main__":
    main()
