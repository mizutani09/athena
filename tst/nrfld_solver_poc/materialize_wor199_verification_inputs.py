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
    dynamic = (repo / "inputs/radiation/athinput.nrfld_fgmres_amr_restart")
    text = dynamic.read_text(encoding="utf-8")
    text = text.replace("<nrfld>", "<nrfld>\nlis_allow_static_amr = true\n"
                        "lis_allow_adaptive_amr = false\n"
                        "lis_method = fgmres\nlis_preconditioner = mg_vcycle", 1)
    target = args.output_dir / "wor199-verify-dynamic-reject-input"
    target.write_text(text, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
