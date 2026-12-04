#!/usr/bin/env python3
"""Add an opt-in FV cell-average similarity initialization in a disposable source."""
import argparse
import difflib
import hashlib
from pathlib import Path


def replace_once(text, old, new):
    assert text.count(old) == 1, f"expected exactly one source anchor: {old[:60]}"
    return text.replace(old, new)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_root", type=Path)
    p.add_argument("patch_out", type=Path)
    a = p.parse_args()
    file = a.source_root/"src/pgen/nrfld_thermal_wave.cpp"
    before = file.read_text()
    after = replace_once(before,
        "bool use_analytic_profile_init, analytic_init_lte;",
        "bool use_analytic_profile_init, analytic_init_lte, analytic_init_cell_average;")
    after = replace_once(after,
        "  analytic_init_lte = pin->GetOrAddBoolean(\"problem\", \"analytic_init_lte\", true);",
        "  analytic_init_lte = pin->GetOrAddBoolean(\"problem\", \"analytic_init_lte\", true);\n"
        "  analytic_init_cell_average = pin->GetOrAddBoolean(\"problem\", \"analytic_init_cell_average\", false);")
    old = """          Real radius_phys = std::sqrt(x_phys * x_phys + y_phys * y_phys + z_phys * z_phys);
          Real temp_phys = ThermalWaveAnalyticTemperature(radius_phys, analytic_init_time_phys);
          egas_code = std::max(GasEnergyCodeFromTemp(temp_phys), egas_floor);
          if (analytic_init_lte) {
            erad_code = std::max(RadiationEnergyCodeFromTemp(temp_phys), erad_floor);
          }
"""
    new = """          Real radius_phys = std::sqrt(x_phys * x_phys + y_phys * y_phys + z_phys * z_phys);
          Real temp_phys = ThermalWaveAnalyticTemperature(radius_phys, analytic_init_time_phys);
          if (analytic_init_cell_average) {
            // Five-point tensor Gauss rule. Gas energy is linear in T; radiation
            // energy is averaged as a conserved T^4 density, independently.
            constexpr Real nodes[5] = {0.0, -0.5384693101056831, 0.5384693101056831,
                                       -0.9061798459386640, 0.9061798459386640};
            constexpr Real weights[5] = {0.5688888888888889, 0.4786286704993665,
                                         0.4786286704993665, 0.2369268850561891,
                                         0.2369268850561891};
            Real mean_t = 0.0;
            Real mean_t4 = 0.0;
            const Real hx = 0.5 * pcoord->dx1v(i) * leng_unit;
            const Real hy = 0.5 * pcoord->dx2v(j) * leng_unit;
            const Real hz = 0.5 * pcoord->dx3v(k) * leng_unit;
            for (int qz = 0; qz < 5; ++qz) {
              for (int qy = 0; qy < 5; ++qy) {
                for (int qx = 0; qx < 5; ++qx) {
                  const Real xq = x_phys + hx * nodes[qx];
                  const Real yq = y_phys + hy * nodes[qy];
                  const Real zq = z_phys + hz * nodes[qz];
                  const Real tq = ThermalWaveAnalyticTemperature(
                      std::sqrt(xq*xq+yq*yq+zq*zq), analytic_init_time_phys);
                  const Real wq = weights[qx]*weights[qy]*weights[qz]/8.0;
                  mean_t += wq*tq;
                  mean_t4 += wq*tq*tq*tq*tq;
                }
              }
            }
            egas_code = std::max(GasEnergyCodeFromTemp(mean_t), egas_floor);
            if (analytic_init_lte) {
              erad_code = std::max(kRadiationConst*mean_t4/egas_unit, erad_floor);
            }
          } else {
            egas_code = std::max(GasEnergyCodeFromTemp(temp_phys), egas_floor);
            if (analytic_init_lte) {
              erad_code = std::max(RadiationEnergyCodeFromTemp(temp_phys), erad_floor);
            }
          }
"""
    after = replace_once(after, old, new)
    file.write_text(after)
    patch = "".join(difflib.unified_diff(before.splitlines(keepends=True),
        after.splitlines(keepends=True), fromfile="a/src/pgen/nrfld_thermal_wave.cpp",
        tofile="b/src/pgen/nrfld_thermal_wave.cpp"))
    a.patch_out.write_text(patch)
    print("source_before_sha256", hashlib.sha256(before.encode()).hexdigest())
    print("source_after_sha256", hashlib.sha256(after.encode()).hexdigest())
    print("patch_sha256", hashlib.sha256(patch.encode()).hexdigest())


if __name__ == "__main__":
    main()
