#!/usr/bin/env python3
"""Run an isolated fixed-source oblique SMR diffusion comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

MASK = {"A": 1, "B": 2, "C": 3, "D": 7}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_text(case, n, kind, output_name, dt, block_size):
    smr = kind != "uniform"
    nx = n if smr else 2*n
    yz = n
    ny = yz if smr else 2*yz
    nz = (n if case == "D" else 8) if smr else (2*n if case == "D" else 16)
    ymax = 1
    zmax = 1 if case == "D" else 8/n
    if max(abs(1/n-ymax/yz), abs(1/n-zmax/(n if case == "D" else 8))) > 1e-14:
        raise ValueError("noncubic root cell")
    if min(nx, ny, nz) < block_size:
        raise ValueError("mesh shorter than a MeshBlock")
    return f"""<job>
problem_id = {output_name}

<output1>
file_type = hst
dcycle = 1
data_format = %.16e

<output2>
file_type = hdf5
variable = uov
id = fields
dcycle = 1000

<time>
cfl_number = 1.0
nlim = 1000
tlim = 0.003
integrator = rk2
xorder = 2
ncycle_out = 1

<mesh>
refinement = {'static' if smr else 'none'}
nx1 = {nx}
x1min = 0.0
x1max = 1.0
ix1_bc = periodic
ox1_bc = periodic
nx2 = {ny}
x2min = 0.0
x2max = {ymax:.17g}
ix2_bc = periodic
ox2_bc = periodic
nx3 = {nz}
x3min = 0.0
x3max = {zmax:.17g}
ix3_bc = periodic
ox3_bc = periodic

<meshblock>
nx1 = {block_size}
nx2 = {block_size}
nx3 = {block_size}

<refinement1>
level = 1
x1min = 0.25
x1max = 0.75
x2min = 0.0
x2max = {ymax:.17g}
x3min = 0.0
x3max = {zmax:.17g}

<hydro>
gamma = 1.6666666666666667
rho_unit = 1.0e-7
egas_unit = 1.0e7
leng_unit = 4.0e10
mu = 1.0
dfloor = 1.0e-12
pfloor = 1.0e-12

<nrfld>
mgmode = MGI
fas = false
smoother = jacobi-rb
prolongation = trilinear
npresmooth = 2
npostsmooth = 2
omega = 1.0
threshold = 1.0e-10
nr_threshold = 1.0e-10
nr_max_iterations = 64
linear_solver = fgmres
fgmres_threshold = 1.0e-10
coarse_solver = direct
coarse_direct_max_cells = 64
cache_coefficient_hierarchy = false
diagnostic_verbosity = 0
failure_policy = abort
ix1_bc = periodic
ox1_bc = periodic
ix2_bc = periodic
ox2_bc = periodic
ix3_bc = periodic
ox3_bc = periodic

<fld>
is_couple = false
only_rad = true
cut_diff = false
include_radiation_force = false
include_mixed_frame_terms = false
fixed_flux_limiter = true
const_opacity = 4.0

<problem>
density_low = 1.0
density_high = 1.0
transverse_amplitude = 0.0
exact_cosine_mode = false
oblique_cosine_mode = true
cosine_axis_mask = {MASK[case]}
verification_fixed_dt = {dt:.17g}
slab_left = 0.25
slab_right = 0.75
interface_width = 0.0
erad_background = 1.0
erad_amplitude = 0.05
pressure = 100.0
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=MASK, required=True)
    p.add_argument("--n", type=int, choices=(32, 64, 128), required=True)
    p.add_argument("--kind", choices=("uniform", "smr_on", "smr_off"), required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dt", type=float, default=0.00025)
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--block-size", type=int, choices=(8, 16), default=8)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    name = f"case{a.case}_n{a.n}_{a.kind}"
    inp = a.out / "input.used"
    inp.write_text(input_text(a.case, a.n, a.kind, name, a.dt, a.block_size))
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("ATHENA_NRFLD_"):
            del env[key]
    env.update({"ATHENA_NRFLD_ENERGY_LEDGER": "1",
                "ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY": "0",
                "ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION":
                    "0" if a.kind == "smr_off" else "1"})
    if a.kind != "uniform":
        env["ATHENA_NRFLD_INTERFACE_LEDGER"] = "1"
        env["ATHENA_NRFLD_FACE_LOG_PREFIX"] = str(a.out.resolve() / "face_rank_")
        if a.case == "B":
            env["ATHENA_NRFLD_SUBFACE_LEDGER"] = "1"
    command = (["mpirun", "-outfile-pattern", str(a.out.resolve() / "mpi-%r.log"),
                "-np", str(a.ranks)] if a.ranks > 1 else []) + [
        str(a.binary.resolve()), "-i", str(inp.resolve()),
        "-d", str(a.out.resolve())]
    started = time.time()
    with (a.out / "run.log").open("w") as log:
        completed = subprocess.run(command, env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
    metadata = {"command": command, "env": {k: v for k, v in env.items()
                if k.startswith("ATHENA_NRFLD_")}, "returncode": completed.returncode,
                "wall_seconds": time.time()-started, "input_sha256": sha(inp),
                "binary_sha256": sha(a.binary), "fixed_source_commit":
                "54494e9ee31c8abf87e2a7b9429748516383dd5d",
                "fixed_src_tree": "62db17d416cd7f2e733b134d95f939a7c33746cf",
                "verification_source_commit": "2edabf29575d1d4a190538e7fe8aa62ff7d6d163",
                "verification_src_tree": "238992be59402a7bff741f782707352baacd8264",
                "meshblock_size": a.block_size}
    (a.out / "command.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2))
    if completed.returncode:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
