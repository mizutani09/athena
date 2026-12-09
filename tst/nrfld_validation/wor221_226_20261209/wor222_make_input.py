#!/usr/bin/env python3
"""Materialize a fixed-source Gaussian diffusion input for one timestep sweep case."""
import argparse
import hashlib
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tst/nrfld_validation"))
from run_suite import effective_settings  # noqa: E402

CHI = 2.99792458e10 / (3 * 1e-7 * 0.4) * 4000 / (4e10)**2
CS = math.sqrt((5 / 3) * 100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--final-time", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixed-hydro", action="store_true",
                        help="freeze the already static gas and use tlim/nlim exactly")
    args = parser.parse_args()
    if args.out.exists() or args.n < 16 or args.n % 8 or args.steps < 1:
        raise ValueError("output must be new and N/steps valid")
    template = ROOT / "inputs/radiation/athinput.nrfld_diff"
    dt = args.final_time / args.steps
    cfl = dt * CS * args.n
    overrides = [
        f"mesh/nx1={args.n}", "mesh/nx2=8", "mesh/nx3=8",
        "meshblock/nx1=8", "meshblock/nx2=8", "meshblock/nx3=8",
        f"mesh/x2max={8/args.n:.17g}", f"mesh/x3max={8/args.n:.17g}",
        f"time/cfl_number={cfl:.17g}", f"time/tlim={args.final_time:.17g}",
        f"time/nlim={args.steps}", f"time/ncycle_out={args.steps}",
        "fld/fixed_flux_limiter=true", "nrfld/linear_solver=fgmres",
        "nrfld/linear_preconditioner=mg_vcycle",
        "nrfld/fgmres_threshold=1e-10", "nrfld/threshold=1e-12",
        "nrfld/nr_threshold=1e-11", "nrfld/failure_policy=abort",
        "job/problem_id=wor222_gaussian", "output1/data_format=%.16e",
        f"output1/dcycle={args.steps}", f"output3/dcycle={args.steps}",
        "output3/dt=-1",
        "output3/ghost_zones=false", f"output3/x2_slice={4/args.n:.17g}",
        f"output3/x3_slice={4/args.n:.17g}",
        "output4/dt=-1", "output4/dcycle=0", "output5/dt=-1",
        "output5/dcycle=0",
    ]
    if args.fixed_hydro:
        overrides.append("hydro/active=fixed")
    settings = effective_settings(template, overrides)
    sections = {}
    for key, value in settings.items():
        section, name = key.split("/", 1)
        sections.setdefault(section, []).append(f"{name} = {value}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n\n".join(
        f"<{section}>\n" + "\n".join(lines)
        for section, lines in sections.items()) + "\n")
    print(f"N={args.n} steps={args.steps} T={args.final_time:.17g} fixed_hydro={args.fixed_hydro} "
          f"dt={dt:.17g} Ddt/dx²={CHI*dt*args.n**2:.17g} "
          f"hydro_CFL={cfl:.17g} sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
