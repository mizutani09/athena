#!/usr/bin/env python3
"""Verify 1-thread/2-thread MPI+OpenMP diffusion output equality."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts/omp_diffusion"


def main() -> None:
    history_equal = (gzip.decompress((ART / "t1.hst.gz").read_bytes()) ==
                     gzip.decompress((ART / "t2.hst.gz").read_bytes()))
    datasets = {}
    for stage in ("initial", "final"):
        with h5py.File(ART / f"t1.{stage}.athdf") as a, \
             h5py.File(ART / f"t2.{stage}.athdf") as b:
            datasets[stage] = {name: bool(np.array_equal(a[name][()], b[name][()]))
                               for name in a if name in b}
    results = {
        "history_byte_equal": history_equal,
        "hdf_dataset_equal": datasets,
        "all_hdf_datasets_equal": all(all(v.values()) for v in datasets.values()),
        "thread_counts": [1, 2],
        "mpi_ranks_per_run": 2,
        "binary_sha256": (ART / "binary.sha256").read_text().split()[0],
    }
    (HERE / "omp_diffusion_results.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results, indent=2))
    assert history_equal and results["all_hdf_datasets_equal"]


if __name__ == "__main__":
    main()
