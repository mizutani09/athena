#!/usr/bin/env python3
"""Run a periodic Fourier diffusion mode against a fixed SMR slab."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_name(mode, lengths, normal, n, kind):
    box = "_".join(format(length, "g").replace(".", "p") for length in lengths)
    return f"m{'_'.join(str(v) for v in mode)}_l{box}_s{normal}_n{n}_{kind}"


def source_id(root):
    if os.environ.get("WOR216_SOURCE_COMMIT") and os.environ.get("WOR216_SRC_TREE"):
        return {"source_commit": os.environ["WOR216_SOURCE_COMMIT"],
                "source_tree": os.environ["WOR216_SRC_TREE"]}
    return {key: subprocess.check_output(["git", "rev-parse", rev], cwd=root,
                                          text=True).strip()
            for key, rev in (("source_commit", "HEAD"), ("source_tree", "HEAD:src"))}


def input_text(mode, normal, n, kind, block, dt, tlim, name, lengths):
    smr = kind != "uniform"
    root_cells = [round(n*length) for length in lengths]
    if any(abs(root/n-length)>1.e-12 for root,length in zip(root_cells,lengths)):
        raise ValueError("Lengths must yield integer root-cell counts")
    cells = root_cells if smr else [2*root for root in root_cells]
    if any(count % block for count in cells):
        raise ValueError("MeshBlock count must be integral")
    mask = sum(1 << a for a, value in enumerate(mode) if value)
    slab = [(.25*length, .75*length) if a == normal else (0., length)
            for a,length in enumerate(lengths)]
    return f"""<job>
problem_id = {name}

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
tlim = {tlim:.17g}
integrator = rk2
xorder = 2
ncycle_out = 1

<mesh>
refinement = {'static' if smr else 'none'}
nx1 = {cells[0]}
x1min = 0.0
x1max = {lengths[0]}
ix1_bc = periodic
ox1_bc = periodic
nx2 = {cells[1]}
x2min = 0.0
x2max = {lengths[1]}
ix2_bc = periodic
ox2_bc = periodic
nx3 = {cells[2]}
x3min = 0.0
x3max = {lengths[2]}
ix3_bc = periodic
ox3_bc = periodic

<meshblock>
nx1 = {block}
nx2 = {block}
nx3 = {block}

<refinement1>
level = 1
x1min = {slab[0][0]}
x1max = {slab[0][1]}
x2min = {slab[1][0]}
x2max = {slab[1][1]}
x3min = {slab[2][0]}
x3max = {slab[2][1]}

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
cosine_axis_mask = {mask}
cosine_mode_n1 = {mode[0]}
cosine_mode_n2 = {mode[1]}
cosine_mode_n3 = {mode[2]}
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
    p.add_argument("--mode", nargs=3, type=int, required=True,
                   metavar=("N1", "N2", "N3"))
    p.add_argument("--lengths", nargs=3, type=float, default=(1.,1.,1.),
                   metavar=("L1", "L2", "L3"))
    p.add_argument("--normal", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--n", type=int, choices=(32, 64, 128), required=True)
    p.add_argument("--kind", choices=("uniform", "smr_on", "smr_off"), required=True)
    p.add_argument("--block-size", type=int, choices=(8, 16), default=8)
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--dt", type=float, default=.00025)
    p.add_argument("--tlim", type=float, default=.003)
    p.add_argument("--subface-ledger", action="store_true")
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not any(a.mode):
        p.error("Fourier vector cannot be zero")
    if any(length<=0 for length in a.lengths):
        p.error("All lengths must be positive")
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    name = run_name(a.mode, a.lengths, a.normal, a.n, a.kind)
    inp = a.out / "input.used"
    inp.write_text(input_text(a.mode, a.normal-1, a.n, a.kind,
                              a.block_size, a.dt, a.tlim, name, a.lengths))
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
        env["ATHENA_NRFLD_FACE_LOG_PREFIX"] = str(a.out.resolve()/"face_rank_")
        if a.subface_ledger:
            env["ATHENA_NRFLD_SUBFACE_LEDGER"] = "1"
    command = (["mpirun", "-outfile-pattern", str(a.out.resolve()/"mpi-%r.log"),
                "-np", str(a.ranks)] if a.ranks > 1 else []) + [
                    str(a.binary.resolve()), "-i", str(inp.resolve()),
                    "-d", str(a.out.resolve())]
    started = time.time()
    with (a.out / "run.log").open("w") as log:
        done = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    root = Path(__file__).resolve().parents[3]
    metadata = {"command": command, "env": {k: v for k, v in env.items()
                if k.startswith("ATHENA_NRFLD_") or k.startswith("ATHENA_WOR216_")},
                "returncode": done.returncode,
                "wall_seconds": time.time()-started, "input_sha256": sha(inp),
                "binary_sha256": sha(a.binary), "mode": a.mode,
                "lengths": a.lengths,
                "slab_normal": a.normal, "root_n": a.n, "kind": a.kind,
                "meshblock_size": a.block_size, "dt": a.dt, "tlim": a.tlim,
                "subface_ledger": a.subface_ledger,
                **source_id(root)}
    (a.out / "command.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(metadata, indent=2))
    if done.returncode:
        raise SystemExit(done.returncode)


if __name__ == "__main__":
    main()
