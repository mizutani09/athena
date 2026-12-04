#!/usr/bin/env python3
"""Summarize validated frozen and nonlinear streaming stage sequences."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main(root=None):
    if root is None:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument("--report",type=Path,required=True)
        root=p.parse_args().report
    names=["streaming_full_stage_n128_d2.json",
           "streaming_full_stage_n128.json",
           "streaming_full_stage_n128_d100.json",
           "streaming_full_stage_n256.json",
           "streaming_full_stage_n512.json",
           "streaming_full_stage_n256_fixed.json",
           "streaming_full_stage_n512_fixed.json"]
    data=[]
    for name in names:
        d=json.loads((root/name).read_text())
        data.append({"case":name.removesuffix(".json"),"n":d["n"],
                     "courant":2.99792458e10*d["dt_nominal_s"]/d["dx_cm"],
                     "frozen_delay_cm":d["frozen"]["x50_delay_from_x0_plus_ct_cm"],
                     "nonlinear_delay_cm":d["nonlinear"]["x50_delay_from_x0_plus_ct_cm"],
                     "lag_delta_cm":d["lag_contribution_to_x50_cm"],
                     "lag_fraction_of_frozen_delay":d["lag_contribution_to_x50_cm"]/
                         d["frozen"]["x50_delay_from_x0_plus_ct_cm"],
                     "frozen_match_max_abs":d["frozen_match_to_Athena_max_abs_erg_cm3"],
                     "nonlinear_max_residual":d["nonlinear_max_accepted_residual"]})
    (root/"streaming_lag_decomposition.json").write_text(json.dumps(data,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    colors={128:"#4477aa",256:"#ee7733",512:"#228833"}
    for row in data:
        c=colors[row["n"]];x=row["courant"]
        ax.plot([x,x],[row["nonlinear_delay_cm"],row["frozen_delay_cm"]],color=c,lw=1.5)
        ax.scatter(x,row["frozen_delay_cm"],color=c,marker="o",s=55)
        ax.scatter(x,row["nonlinear_delay_cm"],color=c,marker="s",s=45)
    for n,c in colors.items():ax.plot([],[],color=c,label=f"N={n}")
    ax.scatter([],[],color="black",marker="o",label="lagged FLD")
    ax.scatter([],[],color="black",marker="s",label="nonlinear face closure")
    ax.set_xscale("log");ax.set_xlim(.007,.8)
    ax.set_xlabel("C = c Δt / Δx")
    ax.set_ylabel("50% contour delay from x0+ct (cm)")
    ax.legend(fontsize=8);ax.grid(alpha=.25)
    fig.savefig(root/"streaming_lag_decomposition.png",dpi=180)
    print(json.dumps(data,indent=2))


if __name__=="__main__":main()
