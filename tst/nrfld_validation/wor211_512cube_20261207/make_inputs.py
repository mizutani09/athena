#!/usr/bin/env python3
"""Materialize 512-cube inputs from the accepted thin-grid physics settings."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "tst/nrfld_validation"))
from run_suite import effective_settings  # noqa: E402


def write_case(template, destination, overrides, remove=()):
    settings = effective_settings(REPO / "inputs/radiation" / template, overrides)
    for key in remove:
        settings.pop(key, None)
    sections = {}
    for key, value in settings.items():
        section, name = key.split("/", 1)
        sections.setdefault(section, []).append("{} = {}".format(name, value))
    destination.write_text("\n\n".join(
        "<{}>\n{}".format(section, "\n".join(lines))
        for section, lines in sections.items()) + "\n")


common = ["mesh/nx1=512", "mesh/nx2=512", "mesh/nx3=512",
          "meshblock/nx1=64", "meshblock/nx2=64", "meshblock/nx3=64",
          "time/nlim=200000", "time/cfl_number=0.03",
          "time/ncycle_out=1000", "output2/dcycle=-1", "output3/dcycle=-1",
          "performance/enabled=true", "performance/warmup=1",
          "output3/ghost_zones=false", "nrfld/linear_solver=fgmres",
          "nrfld/failure_policy=abort", "nrfld/nr_threshold=1e-8",
          "nrfld/threshold=1e-10", "nrfld/nr_backtrack_max=12",
          "nrfld/nr_min_step_scale=0.0001"]
for case, speed in (("pulse_static", "0"), ("pulse_moving", "1.0e6")):
    write_case("athinput.nrfld_advect_pulse", HERE / ("input." + case),
               common + ["mesh/x2min=-512", "mesh/x2max=512",
                         "mesh/x3min=-512", "mesh/x3max=512",
                         "output3/dt=906.75278", "problem/v0=" + speed,
                         "job/problem_id=wor211_" + case],
               remove=("output3/x2_slice", "output3/x3_slice"))
write_case("athinput.nrfld_static_equilibrium", HERE / "input.static_equilibrium",
           common + ["mesh/x3min=-512", "mesh/x3max=512",
                     "output3/dt=1888.84724652487",
                     "job/problem_id=wor211_static_equilibrium"])
