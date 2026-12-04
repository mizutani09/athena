#!/usr/bin/env python3
"""Paired local NR-FLD Schur benchmark before/after conditional MG setup."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "tst/nrfld_solver_poc/athinput.wor199_real_schur_pc_uniform_64x32x32"
CASES = (
    ("native_mg", "fgmres", "mg_vcycle", "csr"),
    ("native_jacobi", "fgmres", "jacobi", "csr"),
    ("lis_mg", "lis_user", "mg_vcycle", "user"),
    ("lis_none", "lis_user", "none", "csr"),
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_text(solver, preconditioner, matrix_format, cycles):
    text = TEMPLATE.read_text()
    text = text.replace("nlim       = 4", "nlim       = " + str(cycles))
    text = text.replace("linear_solver = lis_user", "linear_solver = " + solver)
    text = text.replace("lis_preconditioner = none", "lis_preconditioner = " + preconditioner)
    text = text.replace("lis_matrix_format = csr", "lis_matrix_format = " + matrix_format)
    if solver == "fgmres":
        text += "\n<nrfld>\nlinear_preconditioner = " + preconditioner + "\n"
    return text


def extract(log):
    tag = "LINEAR_LIS_USER" if "[LINEAR_LIS_USER]" in log else "LINEAR_FGMRES"
    lines = [line for line in log.splitlines() if line.startswith("[" + tag + "]")]
    iterations = [int(re.search(r"iterations=(\d+)", line).group(1)) for line in lines]
    residual_key = "true_relative_residual" if tag == "LINEAR_LIS_USER" else "relative_residual"
    residuals = [float(re.search(residual_key + r"=([\deE+.-]+)", line).group(1))
                 for line in lines]
    final = re.findall(r"\[NR\] status=converged.*?final_l2=([\deE+.-]+)", log)
    return len(lines), sum(iterations), max(residuals, default=float("nan")), final[-1] if final else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cycles", type=int, default=20)
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    binaries = {"before": args.before.resolve(), "after": args.after.resolve()}
    for path in binaries.values():
        if not path.is_file():
            ap.error("binary missing: " + str(path))
    fields = ("case", "variant", "rep", "cycles", "ranks", "binary_sha256",
              "input_sha256", "exit", "linear_solves", "linear_iterations",
              "max_true_relative_residual", "last_newton_l2", "elapsed_s",
              "max_rank_rss_kib", "max_rank_s")
    rows = []
    for name, solver, pc, fmt in CASES:
        payload = input_text(solver, pc, fmt, args.cycles)
        for rep in range(args.reps):
            order = ("before", "after") if rep % 2 == 0 else ("after", "before")
            for variant in order:
                run = args.out / name / (variant + "_r" + str(rep + 1))
                run.mkdir(parents=True, exist_ok=True)
                inp = run / "athinput"
                inp.write_text(payload)
                binary = binaries[variant]
                env = os.environ.copy()
                env["WOR199_RANK_TIME_DIR"] = str(run)
                cmd = ["mpirun", "-np", str(args.ranks), "bash", "-c",
                       'exec /usr/bin/time -f "%e,%M" -o '
                       '"$WOR199_RANK_TIME_DIR/rank_${OMPI_COMM_WORLD_RANK}.time" '
                       '"$@"', "bash", str(binary), "-i", str(inp)]
                started = time.monotonic()
                with (run / "stdout.log").open("w") as out, (run / "stderr.log").open("w") as err:
                    result = subprocess.run(cmd, cwd=run, env=env, stdout=out,
                                            stderr=err, timeout=180, check=False)
                elapsed = time.monotonic() - started
                log = (run / "stdout.log").read_text()
                count, iterations, residual, final = extract(log)
                rank_times = [tuple(map(float, p.read_text().strip().split(",")))
                              for p in run.glob("rank_*.time")]
                row = dict(case=name, variant=variant, rep=rep+1, cycles=args.cycles,
                           ranks=args.ranks, binary_sha256=sha256(binary),
                           input_sha256=sha256(inp), exit=result.returncode,
                           linear_solves=count, linear_iterations=iterations,
                           max_true_relative_residual=residual, last_newton_l2=final,
                           elapsed_s=elapsed,
                           max_rank_rss_kib=max((x[1] for x in rank_times), default=-1),
                           max_rank_s=max((x[0] for x in rank_times), default=-1))
                rows.append(row)
                print(name, variant, "rep", rep+1, "exit", result.returncode,
                      "time", round(elapsed, 3), "iter", iterations, flush=True)
                completed_cycles = re.search(
                    r"time=[^\n]*cycle=" + str(args.cycles) + r"\b", log) is not None
                if (result.returncode or count == 0 or not final
                        or not completed_cycles or "FATAL ERROR" in log
                        or "FATAL ERROR" in (run / "stderr.log").read_text()):
                    raise RuntimeError("failed case: " + str(run))
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
