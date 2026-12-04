#!/usr/bin/env python3
"""Compare archived N1024 Mach-5 half-CFL controls after density registration."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from mach5_saved_phase_audit_20261204 import evaluate  # noqa: E402
from plots.plot_radiative_shock import load_analytic_profile  # noqa: E402
from wor67_spike_audit import reference_state  # noqa: E402


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--cfl030",type=Path,required=True)
    parser.add_argument("--cfl015",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    analytic=load_analytic_profile(a.reference)
    state=reference_state(a.reference)
    rows={"CFL 0.30":evaluate(a.cfl030,analytic,state),
          "CFL 0.15":evaluate(a.cfl015,analytic,state)}
    q0,q1=rows.values()
    result={"cases":rows,
            "half_CFL_change_in_numerical_peak_K":q1["numerical_peak_K"]-q0["numerical_peak_K"],
            "half_CFL_change_in_density_registered_residual_K":q1["residual_after_density_phase_fit_K"]-q0["residual_after_density_phase_fit_K"]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"mach5_dt_pair_results.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(6.8,4.2),constrained_layout=True)
    xx=(0,1)
    ax.plot(xx,[q["numerical_peak_K"] for q in rows.values()],"o-",label="numerical spike")
    ax.plot(xx,[q["reference_FV_at_density_fitted_phase_K"] for q in rows.values()],
            "s--",label="density-registered FV reference")
    ax.set_xticks(xx,list(rows))
    ax.set_ylabel("peak gas temperature (K)")
    ax.grid(alpha=.3)
    ax.legend()
    fig.savefig(a.out/"mach5_dt_pair.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
