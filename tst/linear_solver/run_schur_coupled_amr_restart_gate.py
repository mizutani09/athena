#!/usr/bin/env python3
"""Rank-changing restart gate for coupled 3D NR-FLD on adaptive mesh."""
import argparse
import os
from pathlib import Path

import h5py
import numpy as np

from run_schur_regrid_restart_gate import field, launch


def coupled_input():
    source = (Path(__file__).resolve().parents[1] / "nrfld_solver_poc" /
              "athinput.wor201_interface_amr_adaptive_20261203")
    payload = source.read_text()
    begin = payload.index("# Fine region 0.25")
    end = payload.index("<hydro>", begin)
    payload = payload[:begin] + payload[end:]
    changes = (
        ("nlim       = 1", "nlim       = 4"),
        ("nx2        = 8", "nx2        = 16"),
        ("nx3        = 8", "nx3        = 16"),
        ("x2max      = 0.25", "x2max      = 0.5"),
        ("x3max      = 0.25", "x3max      = 0.5"),
        ("numlevel = 2", "numlevel = 2\nderefine_count = 1"),
        ("density_high   = 1.15", "density_high   = 1.0"),
        ("exact_cosine_mode = false",
         "exact_cosine_mode = true\nprofile_axis = 1\ndrift_velocity = 0.05"),
        ("is_couple                 = false", "is_couple                 = true"),
        ("only_rad                  = true", "only_rad                  = false"),
        ("pressure        = 100.0", "pressure        = 0.16"),
        ("cfl_number = 0.3", "cfl_number = 0.03"),
        ("nr_threshold    = 1.0e-10", "nr_threshold    = 1.0e-9"),
        ("diagnostic_verbosity = 1", "diagnostic_verbosity = 0"),
    )
    for old, new in changes:
        if old not in payload:
            raise RuntimeError("Coupled AMR template changed: " + old)
        payload = payload.replace(old, new)
    # Test C permits advective initial flow, but its conservative FLD trial
    # does not permit the mixed-frame term in the operator.
    payload += ("\n<problem>\ntest_regrid_cycle = 2\n"
                "\n<output2>\nfile_type = hdf5\nid = fields\n"
                "variable = uov\ndcycle = 1\n"
                "\n<output3>\nfile_type = rst\nid = restart\ndcycle = 1\n"
                "\n<output4>\nfile_type = hdf5\nid = prim\n"
                "variable = prim\ndcycle = 1\n")
    return payload


def hydro_field(directory):
    files = sorted(directory.glob("*.prim.*.athdf"))
    if not files:
        raise RuntimeError("Missing hydro output in " + str(directory))
    with h5py.File(files[-1]) as stream:
        locations = stream["LogicalLocations"][:]
        levels = stream["Levels"][:]
        order = np.lexsort((locations[:, 2], locations[:, 1],
                            locations[:, 0], levels))
        return (float(stream.attrs["Time"]), locations[order], levels[order],
                stream["prim"][:][:, order])


def compare(reference, candidate, label):
    if (reference[0] != candidate[0]
            or not np.array_equal(reference[1], candidate[1])
            or not np.array_equal(reference[2], candidate[2])):
        raise RuntimeError("AMR restart topology differs: " + label)
    scale = max(1.0, float(np.max(np.abs(reference[3]))))
    gap = float(np.max(np.abs(candidate[3] - reference[3])) / scale)
    if not np.isfinite(gap) or gap > 1.e-10:
        raise RuntimeError(f"AMR restart field differs: {label}: {gap}")
    return gap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ["ATHENA_NRFLD_EXPERIMENTAL_REGRID"] = "1"
    binary = args.binary.resolve()
    payload = coupled_input()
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
        launch(binary, direct, "run", ["-i", "athinput"], backend)
        launch(binary, split, "segment", ["-i", "athinput", "time/nlim=1"],
               backend)
        checkpoints = list(split.glob("*.final.rst"))
        if len(checkpoints) != 1 or len(field(split)[1]) != 72:
            raise RuntimeError("Expected fine-grid checkpoint: " + name)
        launch(binary, split, "resumed",
               ["-r", str(checkpoints[0]), "time/nlim=4"], backend)
        reference = field(direct)
        if len(reference[1]) != 16:
            raise RuntimeError("Expected coarse-grid final state: " + name)
        gap = compare(reference, field(split), name + "/split")
        hydro_gap = compare(hydro_field(direct), hydro_field(split),
                            name + "/split/hydro")
        print(f"{name}: coupled 3D 72→16 blocks, restart 2→2 ranks, "
              f"radiation/opacity difference {gap:.3e}, hydro difference "
              f"{hydro_gap:.3e}; pass", flush=True)
        coarse = list(direct.glob("*.final.rst"))
        if len(coarse) != 1:
            raise RuntimeError("Expected coarse checkpoint: " + name)
        rank_fields = {}
        rank_hydro = {}
        for ranks in (1, 2, 4):
            directory = base / f"repeat_{ranks}rank"
            directory.mkdir(parents=True, exist_ok=True)
            launch(binary, directory, "run",
                   ["-r", str(coarse[0]), "time/nlim=8",
                    "problem/test_regrid_cycle=6"], backend, ranks)
            counts = []
            for path in sorted(directory.glob("*.fields.*.athdf")):
                with h5py.File(path) as stream:
                    counts.append(len(stream["Levels"]))
            rank_fields[ranks] = field(directory)
            rank_hydro[ranks] = hydro_field(directory)
            if 72 not in counts or len(rank_fields[ranks][1]) != 16:
                raise RuntimeError("Second AMR cycle did not occur: " + name)
        for ranks in (1, 4):
            gap = compare(rank_fields[2], rank_fields[ranks],
                          f"{name}/2→{ranks}")
            hydro_gap = compare(rank_hydro[2], rank_hydro[ranks],
                                f"{name}/2→{ranks}/hydro")
            print(f"{name}: second 16→72→16 cycle, restart 2→{ranks} ranks, "
                  f"radiation/opacity difference {gap:.3e}, hydro difference "
                  f"{hydro_gap:.3e}; pass", flush=True)


if __name__ == "__main__":
    main()
