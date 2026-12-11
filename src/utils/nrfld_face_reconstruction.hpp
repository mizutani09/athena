#ifndef UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_
#define UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_

#include <algorithm>
#include <cstdlib>
#include <limits>

#include "../athena_arrays.hpp"
#include "../mesh/mesh.hpp"

namespace NRFLDFaceReconstruction {
inline bool BalancedCubicNormalTrial() {
  static const bool enabled=
      std::getenv("ATHENA_WOR216_BALANCED_CUBIC_NORMAL") != nullptr;
  return enabled;
}

inline bool QuadraticNormalTrial() {
  static const bool enabled=std::getenv("ATHENA_WOR216_QUADRATIC_NORMAL") != nullptr
      || BalancedCubicNormalTrial();
  return enabled;
}

// Cell-average cubic derivative at a face using intervals
// C1=[-2h,-h], C0=[-h,0], F0=[0,h/2], F1=[h/2,h].
// h*G=(2 C1-23 C0)/15+37 F0/30+F1/6.
inline Real BalancedCubicFineGhost(Real c1, Real c0, Real f0, Real f1) {
  return -c1/15.0+(23.0/30.0)*c0+(23.0/60.0)*f0-f1/12.0;
}

inline Real BalancedCubicCoarseGhost(Real c1, Real c0,
                                    Real t1, Real t0, Real f0, Real f1) {
  return (2.0/15.0)*c1-(8.0/15.0)*c0
       +(2.0/15.0)*t1-(23.0/15.0)*t0
       +(37.0/30.0)*f0+f1/6.0;
}

inline bool CoarseTangentTrial() {
  static const bool enabled=std::getenv("ATHENA_WOR216_COARSE_TANGENT") != nullptr;
  return enabled;
}

// Verification-only quadratic interpolation of a coarse cell average to
// the tangential center of one fine subface.  Opposite offsets sum to zero.
inline Real CoarseTangentialOffset(const AthenaArray<Real> &coarse,
                                  const MeshBlock *mb, int face,
                                  int k, int j, int i, int depth=0) {
  const int ck=mb->cks+(k-mb->ks)/2;
  const int cj=mb->cjs+(j-mb->js)/2;
  const int ci=mb->cis+(i-mb->is)/2;
  const int sk=((k-mb->ks)&1) ? 1 : -1;
  const int sj=((j-mb->js)&1) ? 1 : -1;
  const int si=((i-mb->is)&1) ? 1 : -1;
  if (face < 2) {
    const int normal=(face==0 ? mb->cis-1-depth : mb->cie+1+depth);
    return sj*(coarse(0,ck,cj+1,normal)-coarse(0,ck,cj-1,normal))/8.0
         + sk*(coarse(0,ck+1,cj,normal)-coarse(0,ck-1,cj,normal))/8.0
         + sj*sk*(coarse(0,ck+1,cj+1,normal)-coarse(0,ck+1,cj-1,normal)
                 -coarse(0,ck-1,cj+1,normal)+coarse(0,ck-1,cj-1,normal))/64.0;
  }
  if (face < 4) {
    const int normal=(face==2 ? mb->cjs-1-depth : mb->cje+1+depth);
    return si*(coarse(0,ck,normal,ci+1)-coarse(0,ck,normal,ci-1))/8.0
         + sk*(coarse(0,ck+1,normal,ci)-coarse(0,ck-1,normal,ci))/8.0
         + si*sk*(coarse(0,ck+1,normal,ci+1)-coarse(0,ck+1,normal,ci-1)
                 -coarse(0,ck-1,normal,ci+1)+coarse(0,ck-1,normal,ci-1))/64.0;
  }
  const int normal=(face==4 ? mb->cks-1-depth : mb->cke+1+depth);
  return si*(coarse(0,normal,cj,ci+1)-coarse(0,normal,cj,ci-1))/8.0
       + sj*(coarse(0,normal,cj+1,ci)-coarse(0,normal,cj-1,ci))/8.0
       + si*sj*(coarse(0,normal,cj+1,ci+1)-coarse(0,normal,cj+1,ci-1)
               -coarse(0,normal,cj-1,ci+1)+coarse(0,normal,cj-1,ci-1))/64.0;
}

inline Real CoarseReference(const AthenaArray<Real> &coarse,
                           const MeshBlock *mb, int face,
                           int k, int j, int i, int depth=0) {
  const int ck=mb->cks+(k-mb->ks)/2;
  const int cj=mb->cjs+(j-mb->js)/2;
  const int ci=mb->cis+(i-mb->is)/2;
  if (face == 0) return coarse(0,ck,cj,mb->cis-1-depth);
  if (face == 1) return coarse(0,ck,cj,mb->cie+1+depth);
  if (face == 2) return coarse(0,ck,mb->cjs-1-depth,ci);
  if (face == 3) return coarse(0,ck,mb->cje+1+depth,ci);
  if (face == 4) return coarse(0,mb->cks-1-depth,cj,ci);
  return coarse(0,mb->cke+1+depth,cj,ci);
}
// The two fine cells in each tangential direction share one coarse cell.
// Their difference estimates the coarse-center to fine-subface offset for a
// linear field. The same linear expression applies to an iterate and a Jv.
inline Real TangentialOffset(const AthenaArray<Real> &u, int n,
                             const MeshBlock *mb, int face,
                             int k, int j, int i) {
  const int pi=mb->is+((i-mb->is)^1);
  const int pj=mb->js+((j-mb->js)^1);
  const int pk=mb->ks+((k-mb->ks)^1);
  const Real center=u(n,k,j,i);
  // Verification-only option: use the four siblings' exact area mean as
  // the tangential coarse reference.  The mean offset remains zero over
  // each coarse face, so the shared-flux conservation property is retained.
  static const bool bilinear=(std::getenv("ATHENA_WOR216_TANGENTIAL_BILINEAR")
      != nullptr);
  if (bilinear) {
    if (face < 2)
      return 0.75*center-0.25*(u(n,k,pj,i)+u(n,pk,j,i)+u(n,pk,pj,i));
    if (face < 4)
      return 0.75*center-0.25*(u(n,k,j,pi)+u(n,pk,j,i)+u(n,pk,j,pi));
    return 0.75*center-0.25*(u(n,k,j,pi)+u(n,k,pj,i)+u(n,k,pj,pi));
  }
  if (face < 2)
    return 0.5*(center-u(n,k,pj,i))+0.5*(center-u(n,pk,j,i));
  if (face < 4)
    return 0.5*(center-u(n,k,j,pi))+0.5*(center-u(n,pk,j,i));
  return 0.5*(center-u(n,k,j,pi))+0.5*(center-u(n,k,pj,i));
}

// Use one scale for all four subfaces of a coarse face. This retains a
// linear reconstruction when it is positive, and prevents any reconstructed
// coarse radiation energy from becoming negative near a sharp front.
// The common scale preserves the zero area-mean of the four offsets.
inline Real PositiveTangentialScale(const AthenaArray<Real> &base_fine,
                                   const AthenaArray<Real> &base_coarse,
                                   const MeshBlock *mb, int face,
                                   int k, int j, int i) {
  const int pi=mb->is+((i-mb->is)^1);
  const int pj=mb->js+((j-mb->js)^1);
  const int pk=mb->ks+((k-mb->ks)^1);
  Real minimum=0.0;
  if (face < 2) {
    minimum=std::min({minimum,
        TangentialOffset(base_fine,0,mb,face,k,j,i),
        TangentialOffset(base_fine,0,mb,face,k,pj,i),
        TangentialOffset(base_fine,0,mb,face,pk,j,i),
        TangentialOffset(base_fine,0,mb,face,pk,pj,i)});
  } else if (face < 4) {
    minimum=std::min({minimum,
        TangentialOffset(base_fine,0,mb,face,k,j,i),
        TangentialOffset(base_fine,0,mb,face,k,j,pi),
        TangentialOffset(base_fine,0,mb,face,pk,j,i),
        TangentialOffset(base_fine,0,mb,face,pk,j,pi)});
  } else {
    minimum=std::min({minimum,
        TangentialOffset(base_fine,0,mb,face,k,j,i),
        TangentialOffset(base_fine,0,mb,face,k,j,pi),
        TangentialOffset(base_fine,0,mb,face,k,pj,i),
        TangentialOffset(base_fine,0,mb,face,k,pj,pi)});
  }
  if (minimum >= 0.0) return 1.0;
  const Real coarse=CoarseReference(base_coarse,mb,face,k,j,i);
  if (coarse >= -minimum) return 1.0;
  const Real margin=1.0-32.0*std::numeric_limits<Real>::epsilon();
  return margin*std::max(coarse,static_cast<Real>(0.0))/(-minimum);
}

inline Real PositiveTangentialOffset(const AthenaArray<Real> &field,
                                    const AthenaArray<Real> &base_fine,
                                    const AthenaArray<Real> &base_coarse,
                                    const MeshBlock *mb, int face,
                                    int k, int j, int i) {
  return PositiveTangentialScale(base_fine,base_coarse,mb,face,k,j,i)
      *TangentialOffset(field,0,mb,face,k,j,i);
}
}  // namespace NRFLDFaceReconstruction

#endif  // UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_
