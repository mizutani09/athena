#!/usr/bin/env python3
"""Write the small, deterministic NR-FLD inputs used by the Lis verification gate."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configs = {
        "couple": (repo / "inputs/radiation/athinput.nrfld_couple",
                   "linear_solver = fgmres\nlis_method = fgmres\n"
                   "lis_preconditioner = mg_vcycle",
                   "<output2>\nfile_type = hdf5\nid = fields\n"
                   "variable = uov\ndcycle = 20"),
        "marshak": (repo / "inputs/radiation/athinput.nrfld_marshak",
                    "linear_solver = fgmres\nlis_method = fgmres\n"
                    "lis_preconditioner = mg_vcycle\nfailure_policy = abort",
                    "<output5>\nfile_type = hdf5\nid = fields\n"
                    "variable = uov\ndcycle = 34"),
        "shock": (repo / "inputs/radiation/athinput.nrfld_shock_tube",
                  "linear_solver = fgmres\nlis_method = fgmres\n"
                  "lis_preconditioner = mg_vcycle\nfailure_policy = abort\n"
                  "backward_error_convergence = true\n"
                  "nr_accept_l2_threshold = 0\nnr_accept_max_threshold = 0",
                  "<output4>\nfile_type = hdf5\nid = fields\n"
                  "variable = uov\ndcycle = 10"),
        "amr": (repo / "tst/nrfld_solver_poc/athinput.wor199_amr_linearity_gate",
                "lis_method = fgmres\nlis_preconditioner = mg_vcycle\n"
                "lis_allow_static_amr = true",
                "<output2>\nfile_type = hdf5\nid = fields\n"
                "variable = uov\ndcycle = 1"),
    }
    for name, (source, extra_nrfld, extra_output) in configs.items():
        text = source.read_text(encoding="utf-8")
        if text.count("<nrfld>") != 1:
            raise ValueError(f"expected one nrfld block: {source}")
        text = text.replace("<nrfld>", "<nrfld>\n" + extra_nrfld, 1)
        target = args.output_dir / f"wor199-verify-{name}-input"
        target.write_text(text + "\n" + extra_output + "\n", encoding="utf-8")
        print(target)
        if name == "amr":
            # A central cuboid adds coarse/fine faces in all directions:
            # 36 root blocks become 34 coarse + 16 fine leaves.
            cuboid = text.replace("nx2        = 8", "nx2        = 24", 1)
            cuboid = cuboid.replace("nx3        = 8", "nx3        = 24", 1)
            cuboid = cuboid.replace("x2max      = 0.25", "x2max      = 0.75", 1)
            cuboid = cuboid.replace("x3max      = 0.25", "x3max      = 0.75", 1)
            cuboid = cuboid.replace("x2min = 0.0", "x2min = 0.25", 1)
            cuboid = cuboid.replace("x2max = 0.25", "x2max = 0.5", 1)
            cuboid = cuboid.replace("x3min = 0.0", "x3min = 0.25", 1)
            cuboid = cuboid.replace("x3max = 0.25", "x3max = 0.5", 1)
            cuboid = cuboid.replace("transverse_amplitude = 0.0",
                                    "transverse_amplitude = 0.02", 1)
            cuboid = cuboid.replace("nlim       = 1", "nlim       = 4", 1)
            target = args.output_dir / "wor199-static-3d-cuboid-input"
            target.write_text(cuboid + "\n" + extra_output + "\n", encoding="utf-8")
            print(target)
            adaptive_cuboid = cuboid.replace(
                "refinement = static", "refinement = adaptive\n"
                "numlevel = 2\nderefine_count = 1", 1)
            adaptive_cuboid = adaptive_cuboid.replace("nlim       = 4",
                                                      "nlim       = 6", 1)
            adaptive_cuboid = adaptive_cuboid.replace(
                "lis_allow_static_amr = true",
                "lis_allow_static_amr = true\nlis_allow_adaptive_amr = false", 1)
            adaptive_cuboid = adaptive_cuboid.replace(
                "<problem>", "<problem>\ntest_regrid_cycle = 2\n"
                "test_refine_cuboid = true\n"
                "refine_x2min = 0.25\nrefine_x2max = 0.5\n"
                "refine_x3min = 0.25\nrefine_x3max = 0.5", 1)
            target = args.output_dir / "wor199-adaptive-3d-cuboid-input"
            target.write_text(adaptive_cuboid + "\n" + extra_output + "\n",
                              encoding="utf-8")
            print(target)
    dynamic = (repo / "inputs/radiation/athinput.nrfld_fgmres_amr_restart")
    text = dynamic.read_text(encoding="utf-8")
    text = text.replace("<nrfld>", "<nrfld>\nlis_allow_static_amr = true\n"
                        "lis_allow_adaptive_amr = false\n"
                        "lis_method = fgmres\nlis_preconditioner = mg_vcycle", 1)
    target = args.output_dir / "wor199-verify-dynamic-reject-input"
    target.write_text(text, encoding="utf-8")
    print(target)
    # The restart seed has four coarse blocks. A later restart changes only
    # test_regrid_cycle, causing a controlled refine then derefine sequence.
    start = text.index("# Fine region 0.25")
    end = text.index("<hydro>", start)
    coarse_seed = (text[:start] + text[end:])
    coarse_seed = coarse_seed.replace("test_regrid_cycle = 2",
                                      "test_regrid_cycle = -1", 1)
    coarse_seed = coarse_seed.replace("<output3>\nfile_type = rst\ndcycle = 2",
                                      "<output3>\nfile_type = rst\ndcycle = 1", 1)
    target = args.output_dir / "wor199-dynamic-coarse-seed-input"
    target.write_text(coarse_seed, encoding="utf-8")
    print(target)
    # Eight-rank three-dimensional Test C: 72 initial leaf blocks, then 16.
    adaptive_3d = text.replace("nx2        = 8", "nx2        = 16", 1)
    adaptive_3d = adaptive_3d.replace("nx3        = 8", "nx3        = 16", 1)
    adaptive_3d = adaptive_3d.replace("x2max      = 0.25", "x2max      = 0.5", 1)
    adaptive_3d = adaptive_3d.replace("x3max      = 0.25", "x3max      = 0.5", 1)
    adaptive_3d = adaptive_3d.replace("x2max = 0.25", "x2max = 0.5", 1)
    adaptive_3d = adaptive_3d.replace("x3max = 0.25", "x3max = 0.5", 1)
    adaptive_3d = adaptive_3d.replace("<problem>",
                                      "<problem>\ntransverse_amplitude = 0.02", 1)
    target = args.output_dir / "wor199-dynamic-3d-input"
    target.write_text(adaptive_3d, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
