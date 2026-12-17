#ifndef UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_
#define UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_

#include <algorithm>
#include <limits>

#include "../athena_arrays.hpp"
#include "../mesh/mesh.hpp"

namespace NRFLDFaceReconstruction {
inline Real CoarseReference(const AthenaArray<Real> &coarse,
                           const MeshBlock *mb, int face,
                           int k, int j, int i) {
  const int ck=mb->cks+(k-mb->ks)/2;
  const int cj=mb->cjs+(j-mb->js)/2;
  const int ci=mb->cis+(i-mb->is)/2;
  if (face == 0) return coarse(0,ck,cj,mb->cis-1);
  if (face == 1) return coarse(0,ck,cj,mb->cie+1);
  if (face == 2) return coarse(0,ck,mb->cjs-1,ci);
  if (face == 3) return coarse(0,ck,mb->cje+1,ci);
  if (face == 4) return coarse(0,mb->cks-1,cj,ci);
  return coarse(0,mb->cke+1,cj,ci);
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

// Differentiate theta(u)*T(u) on the active positivity-limiter branch.
// At a switch of the minimum subface or limiter branch the mapping is not
// differentiable; use the branch selected by the current Newton iterate.
inline Real PositiveTangentialDirectionalOffset(
    const AthenaArray<Real> &direction_fine,
    const AthenaArray<Real> &direction_coarse,
    const AthenaArray<Real> &base_fine,
    const AthenaArray<Real> &base_coarse,
    const MeshBlock *mb, int face, int k, int j, int i) {
  const int pi=mb->is+((i-mb->is)^1);
  const int pj=mb->js+((j-mb->js)^1);
  const int pk=mb->ks+((k-mb->ks)^1);
  Real minimum=0.0, minimum_direction=0.0;
  auto consider=[&](int kk,int jj,int ii) {
    const Real value=TangentialOffset(base_fine,0,mb,face,kk,jj,ii);
    if (value<minimum) {
      minimum=value;
      minimum_direction=TangentialOffset(
          direction_fine,0,mb,face,kk,jj,ii);
    }
  };
  if (face<2) {
    consider(k,j,i); consider(k,pj,i); consider(pk,j,i); consider(pk,pj,i);
  } else if (face<4) {
    consider(k,j,i); consider(k,j,pi); consider(pk,j,i); consider(pk,j,pi);
  } else {
    consider(k,j,i); consider(k,j,pi); consider(k,pj,i); consider(k,pj,pi);
  }
  const Real t_base=TangentialOffset(base_fine,0,mb,face,k,j,i);
  const Real t_direction=TangentialOffset(direction_fine,0,mb,face,k,j,i);
  if (minimum>=0.0) return t_direction;
  const Real coarse=CoarseReference(base_coarse,mb,face,k,j,i);
  if (coarse>=-minimum) return t_direction;
  if (coarse<=0.0) return 0.0;
  const Real coarse_direction=CoarseReference(
      direction_coarse,mb,face,k,j,i);
  const Real margin=1.0-32.0*std::numeric_limits<Real>::epsilon();
  const Real theta=margin*coarse/(-minimum);
  const Real theta_direction=margin*(coarse_direction/(-minimum)
      +coarse*minimum_direction/(minimum*minimum));
  return theta*t_direction+theta_direction*t_base;
}
}  // namespace NRFLDFaceReconstruction

#endif  // UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_
