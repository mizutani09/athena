#!/usr/bin/env python3
"""Periodic general/ideal FLD MHD energy regression for WOR-112.

Build with --prob=nrfld_performance --eos=general/ideal --flux=hlld_fld
-b -nrmgfld -mpi -hdf5 -h5double, then pass --binary bin/athena.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from performance import input_text  # noqa: E402


def conserved(path):
    with h5py.File(path) as h:
        names = [x.decode() if isinstance(x, bytes) else str(x)
                 for x in h.attrs["VariableNames"]]
        counts = list(map(int, h.attrs["NumVariables"]))
        datasets = [x.decode() if isinstance(x, bytes) else str(x)
                    for x in h.attrs["DatasetNames"]]
        fields = {}
        offset = 0
        for dataset, count in zip(datasets, counts):
            for i in range(count):
                fields[names[offset+i]] = h[dataset][i]
            offset += count
        rho = fields["rho"]
        v2 = sum(fields[f"vel{i}"]**2 for i in (1, 2, 3))
        b2 = sum(fields[f"Bcc{i}"]**2 for i in (1, 2, 3))
        total = fields["press"]/(5.0/3.0-1.0) + 0.5*rho*v2 + 0.5*b2 + fields["Er"]
        assert all(np.isfinite(x).all() for x in fields.values())
        assert np.min(rho) > 0.0 and np.min(fields["press"]) > 0.0
        return float(np.sum(rho)), float(np.sum(total)), float(np.max(np.sqrt(b2)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--mpirun", default="mpirun")
    args = p.parse_args()
    binary = args.binary.resolve()
    if not binary.is_file():
        p.error("binary does not exist")
    config = SimpleNamespace(mode="strong", warmup=0, steps=2, dt=1e-4,
                             resolution=16, block=8)
    with tempfile.TemporaryDirectory(prefix="wor114_mhd_energy_") as temp:
        root = Path(temp)
        for b0 in (0.0, 0.1):
            run = root / f"b{b0}"
            run.mkdir()
            source = input_text(config, ranks=2, enabled=False)
            source = source.replace("mu = 1.0\n", "mu = 1.0\nT_unit = 1.0e4\n")
            source = source.replace("<problem>\n", f"<problem>\nb0 = {b0}\n")
            (run / "athinput").write_text(source)
            command = [args.mpirun, "-n", "2", str(binary), "-i", "athinput"]
            result = subprocess.run(command, cwd=run, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode or "Terminating on cycle limit" not in result.stdout \
                    or "FATAL ERROR" in result.stdout:
                raise RuntimeError(f"b0={b0} failed:\n{result.stdout}")
            residuals = [float(value) for value in re.findall(
                r"\[NR\] status=converged[^\n]*?final_max=([0-9.eE+-]+)", result.stdout)]
            if len(residuals) < 2 or max(residuals) > 1e-7:
                raise AssertionError(f"b0={b0}: nonlinear residuals {residuals}")
            snapshots = sorted(run.glob("benchmark.prim.*.athdf"))
            if len(snapshots) != 2:
                raise AssertionError(f"b0={b0}: expected initial/final HDF5 output")
            mass0, energy0, mag0 = conserved(snapshots[0])
            mass1, energy1, mag1 = conserved(snapshots[1])
            mass_rel = abs(mass1-mass0)/mass0
            energy_rel = abs(energy1-energy0)/abs(energy0)
            if mass_rel > 1e-12 or energy_rel > 1e-8:
                raise AssertionError(f"b0={b0}: mass {mass_rel}, energy {energy_rel}")
            print(f"b0={b0}: mass_rel={mass_rel:.3e} energy_rel={energy_rel:.3e} "
                  f"Bmax_initial={mag0:.6g} Bmax_final={mag1:.6g} "
                  f"max_true_residual={max(residuals):.3e}")


if __name__ == "__main__":
    main()
