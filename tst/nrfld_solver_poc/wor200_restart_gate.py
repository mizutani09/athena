#!/usr/bin/env python3
"""Compare continuous and 2+2-cycle NR-FLD restarts in 1D/2D outflow cases."""
import argparse
import csv
from pathlib import Path
import subprocess

import h5py
import numpy as np

from wor200_coupled_gate import input_text
from wor200_dimension_gate import LAYOUTS

ROOT = Path(__file__).resolve().parents[2]


def field(folder):
    files = sorted(folder.glob("*.fields.*.athdf"))
    if not files:
        raise RuntimeError(f"no HDF5 field in {folder}")
    with h5py.File(files[-1]) as h5:
        return (float(h5.attrs["Time"]), h5["LogicalLocations"][:],
                h5["Levels"][:], h5["user_out_var"][:])


def launch(binary, directory, args, label):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{label}.log").open("w") as log:
        proc = subprocess.run(["mpirun", "-np", "2", str(binary), *args,
                               "-d", str(directory)], stdout=log,
                              stderr=subprocess.STDOUT, timeout=90, check=False)
    output = (directory / f"{label}.log").read_text()
    if proc.returncode or "FATAL ERROR" in output or "Terminating on cycle limit" not in output:
        raise RuntimeError(f"failed {label}: {directory}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "bin/athena")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, axis, mesh, block, extent in LAYOUTS[:2]:
        for solver, label in (("fgmres", "native"), ("lis_user", "lis_user")):
            source = input_text(mesh, block, extent, axis, solver, outflow=True)
            source += ("\n<output2>\nfile_type = hdf5\nid = fields\n"
                       "variable = uov\ndcycle = 2\n<output3>\n"
                       "file_type = rst\nid = restart\ndcycle = 2\n")
            base = args.out / f"{name}_{label}"
            direct, split = base / "direct", base / "split"
            direct.mkdir(parents=True, exist_ok=True)
            split.mkdir(parents=True, exist_ok=True)
            (direct / "athinput").write_text(source)
            (split / "athinput").write_text(source)
            launch(binary, direct, ["-i", str(direct / "athinput")], "direct")
            launch(binary, split, ["-i", str(split / "athinput"),
                                   "time/nlim=2"], "segment")
            checkpoints = list(split.glob("*.final.rst"))
            if len(checkpoints) != 1:
                raise RuntimeError(f"missing checkpoint: {split}")
            launch(binary, split, ["-r", str(checkpoints[0]),
                                   "time/nlim=4"], "resumed")
            a, b = field(direct), field(split)
            topology = np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
            scale = max(1.0, float(np.max(np.abs(a[3]))))
            error = float(np.max(np.abs(a[3]-b[3]))/scale)
            row = dict(case=f"{name}_{label}", ranks=2, cycles="2+2 vs 4",
                       time_difference=abs(a[0]-b[0]), topology_equal=topology,
                       max_scaled_field_error=error,
                       status="pass" if topology and a[0] == b[0]
                           and error <= 1.e-10 else "failed")
            rows.append(row)
            print(row, flush=True)
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
