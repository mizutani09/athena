// Exercise limits of the B/C diagnostic state formula without evolving cells.
#include <cassert>
#include <cmath>
#include <limits>

#include "../../../src/fld/fld.hpp"

int main() {
  for (int mode = 0; mode <= 2; ++mode) {
    const auto uniform = RadFLD::RadiationStarEnergy(mode, 2.0, 1.0/3.0, 1.0);
    assert(uniform.reason == 0 && uniform.energy == 2.0);
  }
  const auto weak_b = RadFLD::RadiationStarEnergy(1, 2.0, 1.0/3.0, 1.01);
  const auto weak_c = RadFLD::RadiationStarEnergy(2, 2.0, 1.0/3.0, 1.01);
  assert(weak_b.reason == 0 && weak_c.reason == 0);
  assert(std::abs(weak_b.energy - weak_c.energy) < 1.0e-4);
  const auto expand_b = RadFLD::RadiationStarEnergy(1, 2.0, 1.0/3.0, 0.1);
  const auto expand_c = RadFLD::RadiationStarEnergy(2, 2.0, 1.0/3.0, 0.1);
  assert(expand_b.reason == 2 && expand_b.energy == 2.0);
  assert(expand_c.reason == 0 && expand_c.energy > 0.0);
  for (int mode = 1; mode <= 2; ++mode) {
    const auto bad = RadFLD::RadiationStarEnergy(mode, 2.0, 1.0/3.0, 0.0);
    assert(bad.reason == 1 && bad.energy == 2.0);
    const auto nan = RadFLD::RadiationStarEnergy(
        mode, 2.0, 1.0/3.0, std::numeric_limits<Real>::quiet_NaN());
    assert(nan.reason == 1 && nan.energy == 2.0);
  }
  const auto overflow = RadFLD::RadiationStarEnergy(
      2, 2.0, 1.0/3.0, std::numeric_limits<Real>::max());
  assert(overflow.reason == 3 && overflow.energy == 2.0);
}
