#!/usr/bin/env python3
"""Add final-only field output and wall-time restart to accepted 512^3 cases."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "tst/nrfld_validation"))
from run_suite import effective_settings  # noqa: E402

for case, tlim in (("pulse_static", "906.75278"),
                   ("pulse_moving", "906.75278"),
                   ("static_equilibrium", "1888.84724652487")):
    base = HERE / ("input." + case)
    settings = effective_settings(base, [
        "meshblock/nx1=32", "meshblock/nx2=32", "meshblock/nx3=32",
        "performance/enabled=false",
        "output2/next_time=" + tlim,
        "output3/next_time=" + tlim,
        "output4/file_type=rst", "output4/dcycle=1000000",
        "output4/next_time=" + tlim,
    ])
    sections = {}
    for key, value in settings.items():
        section, name = key.split("/", 1)
        sections.setdefault(section, []).append("{} = {}".format(name, value))
    (HERE / ("production." + case)).write_text("\n\n".join(
        "<{}>\n{}".format(section, "\n".join(lines))
        for section, lines in sections.items()) + "\n")
