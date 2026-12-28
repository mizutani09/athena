#ifndef NR_MULTIGRID_WOR240_MIXED_FACE_HPP_
#define NR_MULTIGRID_WOR240_MIXED_FACE_HPP_

// Diagnostic-only selection for WOR-240. An ordinary build selects the
// unmodified arithmetic-Planck / surface-Rosseland coefficient (scheme A).
#include "../fld/fld.hpp"

#ifndef WOR240_MIXED_FACE_SCHEME
#define WOR240_MIXED_FACE_SCHEME 0
#endif
#if WOR240_MIXED_FACE_SCHEME < 0 || WOR240_MIXED_FACE_SCHEME > 2
#error WOR240_MIXED_FACE_SCHEME must be 0 (A), 1 (B), or 2 (C)
#endif

namespace RadFLD {
inline Real Wor240FaceRatio(Real p_left, Real p_right, Real r_left,
                           Real r_right, Real inverse_width) {
  if (WOR240_MIXED_FACE_SCHEME == 2) {
    // The positive-opacity experiment has no 0/0 convention.
    if (r_left <= 0.0 || r_right <= 0.0) return InvalidClosureValue();
    return 0.5*(p_left/r_left + p_right/r_right);
  }
  const Real numerator = WOR240_MIXED_FACE_SCHEME == 1
      ? FaceOpacity(p_left, p_right, inverse_width)
      : 0.5*(p_left + p_right);
  const Real denominator = FaceOpacity(r_left, r_right, inverse_width);
  return denominator > 0.0 ? numerator/denominator : InvalidClosureValue();
}

inline Real Wor240MixedDriftFace(const ClosureValues &closure,
                                  Real p_left, Real p_right,
                                  Real r_left, Real r_right,
                                  Real inverse_width,
                                  Real velocity_left, Real velocity_right) {
  const Real velocity_sum = velocity_left + velocity_right;
  if (WOR240_MIXED_FACE_SCHEME == 0) {
    // Preserve the baseline expression and its safe lambda/sigma_R limit.
    return 0.5*(p_left + p_right)*velocity_sum*closure.lambda_over_opacity;
  }
  if (WOR240_MIXED_FACE_SCHEME == 1) {
    return FaceOpacity(p_left, p_right, inverse_width)*velocity_sum
        *closure.lambda_over_opacity;
  }
  return velocity_sum*closure.lambda
      *Wor240FaceRatio(p_left, p_right, r_left, r_right, inverse_width);
}
}  // namespace RadFLD
#endif  // NR_MULTIGRID_WOR240_MIXED_FACE_HPP_
