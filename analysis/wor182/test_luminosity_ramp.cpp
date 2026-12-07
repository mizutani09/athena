#include <cassert>
#include <cmath>
#include "../../src/pgen/scf_luminosity.hpp"
int main() {
  using scf_luminosity::Ramp;
  assert(Ramp(0.,0.,0.) == 1.);
  assert(Ramp(0.,2.,4.) == 0.);
  assert(Ramp(2.,2.,4.) == 0.);
  assert(Ramp(4.,2.,4.) == 0.5);
  assert(Ramp(6.,2.,4.) == 1.);
  // Restart at t=4 must continue with half luminosity, not ramp from zero.
  // Integral through t=10 is 2 (ramp) + 4 (full luminosity).
  double integrated=0.;
  for (int i=0; i<1000; ++i) {
    const double t=0.01*i, dt=0.01;
    integrated += dt/6*(Ramp(t,2.,4.)+4*Ramp(t+dt/2,2.,4.)
                         +Ramp(t+dt,2.,4.));
  }
  assert(std::abs(integrated-6.) < 1.e-12);
}
