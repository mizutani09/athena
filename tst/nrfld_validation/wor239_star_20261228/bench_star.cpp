// Standalone fixed-input cost control for the inlined radiation-state formulas.
#include <array>
#include <chrono>
#include <cstdio>

#include "../../../src/fld/fld.hpp"

int main() {
  constexpr int ntable = 1024;
  constexpr int iterations = 8000000;
  std::array<Real, ntable> ratio, lambda;
  for (int j = 0; j < ntable; ++j) {
    ratio[j] = 0.65 + 0.7 * (static_cast<Real>((j * 127) % ntable) / ntable);
    lambda[j] = (static_cast<Real>((j * 61) % ntable) / ntable) / 3.0;
  }
  volatile Real sink = 0.0;
  std::puts("mode,repeat,ns_per_face");
  for (int repeat = 0; repeat < 7; ++repeat) {
    for (int mode = 0; mode <= 2; ++mode) {
      Real sum = 0.0;
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < iterations; ++i) {
        const int j = i & (ntable - 1);
        sum += RadFLD::RadiationStarEnergy(mode, 0.2 + 0.001*j,
                                           lambda[j], ratio[j]).energy;
      }
      const auto stop = std::chrono::steady_clock::now();
      sink += sum;
      const double ns = std::chrono::duration<double, std::nano>(stop - start).count()
                        / iterations;
      std::printf("%c,%d,%.17g\n", 'A' + mode, repeat, ns);
    }
  }
  if (sink < 0.0) std::puts("unreachable");
}
