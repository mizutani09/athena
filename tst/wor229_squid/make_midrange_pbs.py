#!/usr/bin/env python3
"""Generate a SQUID job script for an adaptively selected 65–126-node size."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("probe", "full"))
    parser.add_argument("nodes", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if not 65 <= args.nodes <= 126:
        parser.error("nodes must be 65–126; the 127-node one-block/rank layout is elongated")
    body = ("run_full76_midrange_probe_body.sh" if args.mode == "probe"
            else "run_full76_body.sh")
    wall = "00:05:00" if args.mode == "probe" else "00:45:00"
    watchdog = "export WOR229_MIDRANGE_WATCHDOG=1\n" if args.mode == "full" else ""
    path = args.output_dir / f"run_full76_{args.mode}_n{args.nodes}.pbs"
    path.write_text(f"""#!/bin/bash
#PBS -q SQUID
#PBS --group=K2513
#PBS -T intmpi
#PBS -b {args.nodes}
#PBS -l cpunum_job=76,elapstim_req={wall}
export WOR229_NODES={args.nodes}
{watchdog}exec bash "${{PBS_O_WORKDIR:?}}/{body}"
""")
    print(path)


if __name__ == "__main__":
    main()
