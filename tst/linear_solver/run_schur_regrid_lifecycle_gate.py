#!/usr/bin/env python3
"""Check Schur block ownership through controlled AMR refine and derefine."""
import argparse
import os
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    source = (Path(__file__).resolve().parents[1] / "nrfld_solver_poc" /
              "athinput.wor201_interface_amr_adaptive_20261203")
    payload = source.read_text()
    # Start with four coarse blocks. The problem generator refines near the
    # pulse, then removes all fine blocks at cycle 2.
    begin = payload.index("# Fine region 0.25")
    end = payload.index("<hydro>", begin)
    payload = payload[:begin] + payload[end:]
    payload = payload.replace("nlim       = 1", "nlim       = 4")
    payload = payload.replace("numlevel = 2", "numlevel = 2\nderefine_count = 1")
    payload += "\n<problem>\ntest_regrid_cycle = 2\n"
    for name, extra, backend in (
        ("mg", "", 1),
        ("jacobi", "\n<nrfld>\nlinear_preconditioner = jacobi\n"
         "post_schur_smooth = 4\nnr_mg_coarse_retry_max = 1\n", 0),
    ):
        directory = args.out / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "athinput").write_text(payload + extra)
        env = dict(os.environ, ATHENA_TRACE_DTOR="1")
        with (directory / "run.log").open("w") as log:
            result = subprocess.run(
                ["mpirun", "-np", "2", str(binary), "-i", "athinput"],
                cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                timeout=120)
        output = (directory / "run.log").read_text()
        selected = re.search(r"\[SCHUR_DRIVER\].*mg_backend=(\d+)", output)
        capability = re.search(r"\[SCHUR_DRIVER\].*coarse_scale_supported=(\d+)",
                               output)
        summary = re.search(
            r"Number of MeshBlocks = (\d+); (\d+)\s+created, (\d+) destroyed",
            output)
        nr_destroyed = len(re.findall(r"\[DTOR\] MeshBlock gid=\d+ delete pnr", output))
        mg_destroyed = len(re.findall(r"\[DTOR\] linearMG block=\d+ delete", output))
        expected = nr_destroyed if backend else 0
        if (result.returncode or not selected or int(selected.group(1)) != backend
                or not capability or int(capability.group(1)) != backend
                or not summary or tuple(map(int, summary.groups())) != (4, 14, 14)
                or nr_destroyed != 22 or mg_destroyed != expected
                or (backend == 0 and "nr_mg_coarse_retry_max is ignored" not in output)
                or "Terminating on cycle limit" not in output):
            raise RuntimeError(f"Schur regrid lifecycle failed: {directory}")
        print(f"{name}: 14 created, 14 destroyed; NR blocks={nr_destroyed}, "
              f"MG blocks={mg_destroyed}; pass", flush=True)


if __name__ == "__main__":
    main()
