#!/usr/bin/env python3
"""Compare paired and scalar table lookup through the test opacity pgen.

Build first with --prob=test_opacity_table -nrmgfld -mpi -hdf5. The pgen
intentionally terminates after its opacity probe, so require its exact-match
marker and the expected intentional-error marker rather than the exit code.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import h5py
import numpy as np


def write_table(path, axis, log_values):
    values = np.array([[1.0, 2.3, 3.7], [4.1, 5.5, 6.6], [7.4, 8.8, 9.9]])
    axis_name = {"trho": "log10_density", "tp": "log10_pressure", "tr": "logR"}[axis]
    axis_values = {"trho": [-12.0, -10.0, -8.0],
                   "tp": [2.0, 3.0, 4.0], "tr": [-6.0, -4.0, -2.0]}[axis]
    with h5py.File(path, "w") as h:
        h.create_dataset("axes/log10_temperature", data=[3.0, 4.0, 5.0])
        h.create_dataset("axes/" + axis_name, data=axis_values)
        prefix = "log10_" if log_values else ""
        scale = 0.1 if log_values else 1.0
        h.create_dataset("kappa/" + prefix + "planck", data=values*scale)
        h.create_dataset("kappa/" + prefix + "rosseland", data=values*scale*0.7+0.3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error("binary does not exist")
    source_input = repo / "inputs/radiation/athinput.test_opacity_table"
    cases = [
        ("interior", "trho", False, 1e-11, 10**3.5, "error"),
        ("node", "trho", False, 1e-10, 1e4, "error"),
        ("boundary", "trho", False, 1e-8, 1e5, "error"),
        ("clamp", "trho", False, 1e-13, 1e6, "clamp"),
        ("extrapolate", "trho", False, 1e-13, 1e6, "extrapolate"),
        ("tp_log", "tp", True, 1e-10, 1e4, "error"),
        ("tr_log", "tr", True, 1e-10, 1e4, "error"),
    ]
    with tempfile.TemporaryDirectory(prefix="wor114_opacity_pair_") as tmp:
        work = Path(tmp)
        input_path = work / "athinput"
        shutil.copyfile(source_input, input_path)
        with input_path.open("a") as stream:
            stream.write("\nopacity_probe_pair_compare = true\n")
        for name, axis, log_values, rho, temp, policy in cases:
            table = work / (name + ".h5")
            write_table(table, axis, log_values)
            command = [args.mpirun, "-n", "1", str(binary), "-i", str(input_path),
                       "fld/opacity_table_file=" + str(table),
                       "fld/opacity_table_axis=" + axis,
                       "fld/opacity_table_domain_policy=" + policy,
                       "problem/rho=" + repr(rho), "problem/temp=" + repr(temp)]
            result = subprocess.run(command, cwd=work, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, check=False)
            output = result.stdout
            if ("OPACITY_PAIR_COMPARE exact_match=1" not in output
                    or "### INTENTIONAL ERROR" not in output
                    or "opacity pair comparison:" in output):
                raise RuntimeError(f"{name} failed:\n{output}")
            print(f"{name}: exact match")


if __name__ == "__main__":
    main()
