#!/usr/bin/env python3
"""Plot the acyclic three-dependency closed-box task-graph controls."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary=json.loads((args.raw/"summary.json").read_text())
    curves={}
    for name,path in [("000 fixed",args.fixed),("001",args.raw/"001/nrfld_closed_box.hst"),
                      ("010",args.raw/"010/nrfld_closed_box.hst"),
                      ("011",args.raw/"011/nrfld_closed_box.hst"),
                      ("110",args.raw/"110/nrfld_closed_box.hst"),
                      ("111 old",args.old)]:
        a=np.loadtxt(path)
        curves[name] = (a[:,0], a[:,17]/a[0,17]-1, a[:,18]/a[0,18]-1)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for name in ["000 fixed","001","010","011","110","111 old"]:
        t,m,e=curves[name]
        kw={"lw":2,"alpha":.8} if name in ("000 fixed","010") else {"lw":1,"alpha":.55}
        axes[0].plot(t,m,label=name,**kw)
        axes[1].plot(t,e,label=name,**kw)
    axes[0].set_ylabel("relative mass change")
    axes[1].set_ylabel("relative gas + radiation energy change")
    for ax in axes:
        ax.set_xlabel("time")
        ax.grid(alpha=.3)
    axes[1].legend(fontsize=8)
    args.out.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out/"closed_schedule_factorial.png",dpi=180)
    report={"bit_order":summary["bit_order"],
            "invalid_cyclic_graph_variants":summary["invalid_cyclic_graph_variants"],
            "cases":summary["cases"]}
    for name in ("000 fixed","111 old"):
        t,m,e=curves[name]
        report["cases"][name]={"cycles":len(t)-1,"final_mass_rel":float(m[-1]),
                               "final_total_energy_rel":float(e[-1])}
    (args.out/"closed_schedule_factorial_results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":main()
