#!/usr/bin/env python3
"""Compare continuous and restarted Schur solves across AMR topology changes."""
import argparse
import os
from pathlib import Path
import re
import subprocess

import h5py
import numpy as np


def field(directory):
    files = sorted(directory.glob("*.fields.*.athdf"))
    if not files:
        raise RuntimeError(f"Missing field output in {directory}")
    with h5py.File(files[-1]) as stream:
        locations = stream["LogicalLocations"][:]
        levels = stream["Levels"][:]
        values = stream["user_out_var"][:]
        order = np.lexsort((locations[:, 2], locations[:, 1],
                            locations[:, 0], levels))
        return (float(stream.attrs["Time"]), locations[order], levels[order],
                values[:, order])


def launch(binary, directory, name, args, backend, ranks=2):
    env = dict(os.environ, ATHENA_TRACE_DTOR="1")
    with (directory / f"{name}.log").open("w") as log:
        result = subprocess.run(["mpirun", "-np", str(ranks), str(binary), *args],
                                cwd=directory, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=120)
    output = (directory / f"{name}.log").read_text()
    nr_destroyed = len(re.findall(r"\[DTOR\] MeshBlock gid=\d+ delete pnr", output))
    mg_destroyed = len(re.findall(r"\[DTOR\] linearMG block=\d+ delete", output))
    selected = re.search(r"\[SCHUR_DRIVER\].*mg_backend=(\d+)", output)
    if (result.returncode or "Terminating on cycle limit" not in output
            or not selected or int(selected.group(1)) != backend
            or nr_destroyed == 0 or mg_destroyed != (nr_destroyed if backend else 0)):
        raise RuntimeError(f"Schur restart lifecycle failed: {directory}/{name}.log")
    return nr_destroyed, mg_destroyed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    source = (Path(__file__).resolve().parents[1] / "nrfld_solver_poc" /
              "athinput.wor201_interface_amr_adaptive_20261203")
    payload = source.read_text()
    begin = payload.index("# Fine region 0.25")
    end = payload.index("<hydro>", begin)
    payload = payload[:begin] + payload[end:]
    payload = payload.replace("nlim       = 1", "nlim       = 4")
    payload = payload.replace("numlevel = 2", "numlevel = 2\nderefine_count = 1")
    payload += ("\n<problem>\ntest_regrid_cycle = 2\n"
                "\n<output2>\nfile_type = hdf5\nid = fields\n"
                "variable = uov\ndcycle = 1\n"
                "\n<output3>\nfile_type = rst\nid = restart\ndcycle = 1\n")
    for name, extra, backend in (
        ("mg", "", 1),
        ("jacobi", "\n<nrfld>\nlinear_preconditioner = jacobi\n"
         "post_schur_smooth = 4\n", 0),
    ):
        base = args.out / name
        direct, split = base / "direct", base / "split"
        direct.mkdir(parents=True, exist_ok=True)
        split.mkdir(parents=True, exist_ok=True)
        (direct / "athinput").write_text(payload + extra)
        (split / "athinput").write_text(payload + extra)
        direct_counts = launch(binary, direct, "run", ["-i", "athinput"], backend)
        segment_counts = launch(binary, split, "segment",
                                ["-i", "athinput", "time/nlim=1"], backend)
        checkpoint = list(split.glob("*.final.rst"))
        if len(checkpoint) != 1:
            raise RuntimeError(f"Expected one checkpoint in {split}")
        intermediate = field(split)
        resumed_counts = launch(binary, split, "resumed",
                                ["-r", str(checkpoint[0]), "time/nlim=4"], backend)
        continuous, restarted = field(direct), field(split)
        same_topology = (np.array_equal(continuous[1], restarted[1])
                         and np.array_equal(continuous[2], restarted[2]))
        scale = max(1.0, float(np.max(np.abs(continuous[3]))))
        difference = float(np.max(np.abs(continuous[3]-restarted[3]))/scale)
        if (len(intermediate[1]) != 18 or len(continuous[1]) != 4
                or not same_topology or continuous[0] != restarted[0]
                or not np.isfinite(difference) or difference > 1.e-10):
            raise RuntimeError(f"Schur AMR restart field mismatch: {name}: {difference}")
        print(f"{name}: 4→18 checkpoint→4 blocks, scaled field difference "
              f"{difference:.3e}, destroyed direct/segment/resumed "
              f"{direct_counts}/{segment_counts}/{resumed_counts}; pass", flush=True)
        # Reopen the coarse checkpoint with a later derefinement cycle. This
        # produces a second 4→18→4 transition and tests MPI repartitioning.
        coarse_checkpoint = list(direct.glob("*.final.rst"))
        if len(coarse_checkpoint) != 1:
            raise RuntimeError(f"Expected coarse checkpoint in {direct}")
        rank_fields = {}
        for ranks in (1, 2, 4):
            directory = base / f"repeat_{ranks}rank"
            directory.mkdir(parents=True, exist_ok=True)
            launch(binary, directory, "run",
                   ["-r", str(coarse_checkpoint[0]), "time/nlim=8",
                    "problem/test_regrid_cycle=6"], backend, ranks)
            sequence = sorted(directory.glob("*.fields.*.athdf"))
            counts = []
            for path in sequence:
                with h5py.File(path) as stream:
                    counts.append(len(stream["Levels"]))
            rank_fields[ranks] = field(directory)
            log = (directory / "run.log").read_text()
            summary = re.search(
                r"Number of MeshBlocks = (\d+); (\d+)\s+created, (\d+) destroyed",
                log)
            if (18 not in counts or len(rank_fields[ranks][1]) != 4
                    or not summary or tuple(map(int, summary.groups())) != (4, 14, 14)):
                raise RuntimeError(f"Second AMR cycle did not occur: {directory}")
        reference = rank_fields[2]
        for ranks in (1, 4):
            candidate = rank_fields[ranks]
            if (candidate[0] != reference[0]
                    or not np.array_equal(candidate[1], reference[1])
                    or not np.array_equal(candidate[2], reference[2])):
                raise RuntimeError(f"Rank-change restart topology differs: {name}/{ranks}")
            scale = max(1.0, float(np.max(np.abs(reference[3]))))
            gap = float(np.max(np.abs(candidate[3]-reference[3]))/scale)
            if not np.isfinite(gap) or gap > 1.e-10:
                raise RuntimeError(f"Rank-change restart field differs: {name}/{ranks}: {gap}")
            print(f"{name}: second 4→18→4 cycle, restart 2→{ranks} ranks, "
                  f"scaled field difference {gap:.3e}; pass", flush=True)


if __name__ == "__main__":
    main()
