#!/usr/bin/env python3
"""Read-only spatial A/B audit at a matched Cartesian collapse HDF state."""
import argparse
import hashlib
import json

import h5py
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    result = {
        "baseline_sha256": sha256(args.baseline),
        "candidate_sha256": sha256(args.candidate),
        "roi_definition": "45 < radius_AU < 55 and z_AU > 40",
        "center_definition": "radius_AU < 1",
    }
    with h5py.File(args.baseline) as a, h5py.File(args.candidate) as b:
        for attr in ("NumCycles", "NumMeshBlocks"):
            if a.attrs[attr] != b.attrs[attr]:
                raise ValueError(f"mismatched {attr}")
            result[attr] = int(a.attrs[attr])
        for key in ("Levels", "LogicalLocations"):
            if not np.array_equal(a[key][:], b[key][:]):
                raise ValueError(f"mismatched {key}")
        names = [x.decode() for x in a.attrs["VariableNames"]]
        x = a["x1v"][:][:, None, None, :]
        y = a["x2v"][:][:, None, :, None]
        z = a["x3v"][:][:, :, None, None]
        radius = np.sqrt(x*x + y*y + z*z)
        shape = a["hydro"].shape[1:]
        roi = np.broadcast_to((radius > 45) & (radius < 55) & (z > 40), shape)
        center = np.broadcast_to(radius < 1, shape)
        result["roi_cells"] = int(roi.sum())
        result["center_cells"] = int(center.sum())
        for name in ("rho_cgs", "Tgas_K", "Trad_K", "Pgas_cgs", "B_G", "Etot"):
            index = names.index(name)
            old = a["hydro"][index].astype(np.float64)
            new = b["hydro"][index].astype(np.float64)
            rel = np.abs(new-old)/np.maximum(np.abs(old), 1e-300)
            result[name] = {
                "roi_mean_abs_relative_difference": float(np.mean(rel[roi])),
                "roi_max_abs_relative_difference": float(np.max(rel[roi])),
                "center_max_abs_relative_difference": float(np.max(rel[center])),
                "roi_baseline_min": float(np.min(old[roi])),
                "roi_candidate_min": float(np.min(new[roi])),
            }
        for label, file in (("baseline", a), ("candidate", b)):
            rho = file["hydro"][names.index("rho_cgs")]
            block, k, j, i = np.unravel_index(np.argmax(rho), rho.shape)
            result[label+"_density_maximum"] = {
                "rho_g_cm3": float(rho[block, k, j, i]),
                "xyz_AU": [float(file["x1v"][block, i]),
                           float(file["x2v"][block, j]),
                           float(file["x3v"][block, k])],
            }
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
