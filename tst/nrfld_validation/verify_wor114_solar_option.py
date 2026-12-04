#!/usr/bin/env python3
"""Check omitted/false identity and enabled behavior of the solar boundary option."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import h5py
import numpy as np


def set_value(source, section, key, value):
    pattern = rf"(?ms)(^<{section}>\s*$)(.*?)(?=^<|\Z)"
    match = re.search(pattern, source)
    if match is None:
        raise ValueError(f"missing section {section}")
    body = match.group(2)
    line = rf"(?m)^{re.escape(key)}\s*=.*$"
    if re.search(line, body):
        body = re.sub(line, f"{key} = {value}", body, count=1)
    else:
        body = f"\n{key} = {value}" + body
    return source[:match.start(2)] + body + source[match.end(2):]


def fields(path):
    result = {}
    with h5py.File(path) as h:
        names = [x.decode() if isinstance(x, bytes) else str(x)
                 for x in h.attrs["VariableNames"]]
        offset = 0
        for dataset, count in zip(h.attrs["DatasetNames"], h.attrs["NumVariables"]):
            dataset = dataset.decode() if isinstance(dataset, bytes) else str(dataset)
            for index in range(int(count)):
                result[names[offset + index]] = h[dataset][index]
            offset += int(count)
        result["time"] = np.asarray(h.attrs["Time"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    binary = args.binary.resolve()
    data = args.data.resolve()
    source = args.input.read_text()
    for section, key, value in (
            ("mesh", "nx1", "32"), ("mesh", "nx2", "32"),
            ("mesh", "nx3", "16"), ("meshblock", "nx1", "8"),
            ("meshblock", "nx2", "8"), ("meshblock", "nx3", "8"),
            ("time", "nlim", "2"), ("time", "ncycle_out", "2"),
            ("output7", "dt", "1.0e-8"),
            ("output8", "dt", "1.0e-8")):
        source = set_value(source, section, key, value)
    record = {"binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "source_input_sha256": hashlib.sha256(source.encode()).hexdigest(),
              "runs": {}, "default_false_identical": False,
              "enabled_changes_fields": False}
    with tempfile.TemporaryDirectory(prefix="wor114_solar_option_") as temp:
        root = Path(temp)
        outputs = {}
        for name, value in (("default", None), ("false", "false"),
                            ("enabled", "true")):
            run = root / name
            run.mkdir()
            (run / "data").symlink_to(data, target_is_directory=True)
            current = source if value is None else set_value(
                source, "problem", "reconstruct_top_face_opacity", value)
            (run / "athinput").write_text(current)
            result = subprocess.run([args.mpirun, "-n", "2", str(binary),
                                     "-i", "athinput"], cwd=run, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode or "FATAL ERROR" in result.stdout or \
                    "Terminating on cycle limit" not in result.stdout:
                raise RuntimeError(f"{name} failed:\n{result.stdout}")
            statuses = re.findall(r"\[NR\] status=([^\s]+)", result.stdout)
            accepted = [x for x in statuses if x != "dt_zero_initialization"]
            if len(accepted) < 2 or any(x != "converged" for x in accepted):
                raise AssertionError(f"{name} Newton statuses: {statuses}")
            paths = sorted(run.glob("*.prim_full.*.athdf"))
            if len(paths) < 2:
                raise AssertionError(f"{name}: expected initial and final full volumes")
            outputs[name] = fields(paths[-1])
            record["runs"][name] = {"newton_statuses": statuses,
                                    "final_time": float(outputs[name]["time"])}
        names = outputs["default"].keys()
        if any(names != output.keys() for output in outputs.values()):
            raise AssertionError("different HDF fields")
        if any(not np.isfinite(array).all() for output in outputs.values()
               for array in output.values()):
            raise AssertionError("nonfinite HDF field")
        record["default_false_identical"] = all(
            np.array_equal(outputs["default"][name], outputs["false"][name])
            for name in names)
        record["enabled_changes_fields"] = any(
            not np.array_equal(outputs["default"][name], outputs["enabled"][name])
            for name in names if name != "time")
        if not record["default_false_identical"] or not record["enabled_changes_fields"]:
            raise AssertionError("solar option identity/activation gate failed")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
