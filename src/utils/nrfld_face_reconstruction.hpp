#ifndef UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_
#define UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_

#include <algorithm>
#include <cmath>
#include <limits>

#include "../athena_arrays.hpp"
#include "../mesh/mesh.hpp"
#include "nrfld_prototype_flags.hpp"

namespace NRFLDFaceReconstruction {
// Opt-in candidate; the publication default remains unchanged.
inline bool GuardedQuadraticInterface() {
  static const bool requested=NRFLDPrototype::Flag(
      "ATHENA_NRFLD_GUARDED_QUADRATIC_INTERFACE");
  // FLD::FLD configures the default operator before NRFLD and its boundary
  // calls. Cache the immutable environment/default checks: this predicate
  // is evaluated on every face during each Krylov action. The retry override
  // remains dynamic, so a full-solve fallback still uses the original path.
  static const bool configured=requested && NRFLDPrototype::SharedCoeff()
      && NRFLDPrototype::TangentialReconstruction();
  return configured && NRFLDPrototype::TangentialOverride()!=0;
}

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
inline Real CoarseTangentialOffset(const AthenaArray<Real> &coarse,
                                  const MeshBlock *mb, int face,
                                  int k, int j, int i) {
  const int ck=mb->cks+(k-mb->ks)/2;
  const int cj=mb->cjs+(j-mb->js)/2;
  const int ci=mb->cis+(i-mb->is)/2;
  const int sk=((k-mb->ks)&1) ? 1 : -1;
  const int sj=((j-mb->js)&1) ? 1 : -1;
  const int si=((i-mb->is)&1) ? 1 : -1;
  if (face < 2) {
    const int normal=(face==0 ? mb->cis-1 : mb->cie+1);
    return sj*(coarse(0,ck,cj+1,normal)-coarse(0,ck,cj-1,normal))/8.0
         + sk*(coarse(0,ck+1,cj,normal)-coarse(0,ck-1,cj,normal))/8.0
         + sj*sk*(coarse(0,ck+1,cj+1,normal)-coarse(0,ck+1,cj-1,normal)
                 -coarse(0,ck-1,cj+1,normal)+coarse(0,ck-1,cj-1,normal))/64.0;
  }
  if (face < 4) {
    const int normal=(face==2 ? mb->cjs-1 : mb->cje+1);
    return si*(coarse(0,ck,normal,ci+1)-coarse(0,ck,normal,ci-1))/8.0
         + sk*(coarse(0,ck+1,normal,ci)-coarse(0,ck-1,normal,ci))/8.0
         + si*sk*(coarse(0,ck+1,normal,ci+1)-coarse(0,ck+1,normal,ci-1)
                 -coarse(0,ck-1,normal,ci+1)+coarse(0,ck-1,normal,ci-1))/64.0;
  }
  const int normal=(face==4 ? mb->cks-1 : mb->cke+1);
  return si*(coarse(0,normal,cj,ci+1)-coarse(0,normal,cj,ci-1))/8.0
       + sj*(coarse(0,normal,cj+1,ci)-coarse(0,normal,cj-1,ci))/8.0
       + si*sj*(coarse(0,normal,cj+1,ci+1)-coarse(0,normal,cj+1,ci-1)
               -coarse(0,normal,cj-1,ci+1)+coarse(0,normal,cj-1,ci-1))/64.0;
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

// Directional derivative of theta(u)*T(u) on the active limiter branch.
// This is used only by the guarded-interface trial when its linear fallback
// is active. At a branch switch the limiter is nonsmooth; the base-state
// active branch defines the linear action.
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
inline bool QuadraticNormalSafe(const AthenaArray<Real> &base_fine,
                                const AthenaArray<Real> &base_coarse,
                                const MeshBlock *mb, int face,
                                int k, int j, int i,
                                bool *state_ready=nullptr) {
  const int ii=i+(face==0 ? 1 : face==1 ? -1 : 0);
  const int jj=j+(face==2 ? 1 : face==3 ? -1 : 0);
  const int kk=k+(face==4 ? 1 : face==5 ? -1 : 0);
  const Real f0=base_fine(0,k,j,i);
  const Real f1=base_fine(0,kk,jj,ii);
  const Real offset=CoarseTangentialOffset(base_coarse,mb,face,k,j,i);
  const Real c=CoarseReference(base_coarse,mb,face,k,j,i)+offset;
  if (state_ready != nullptr) *state_ready=std::isfinite(f0) && std::isfinite(c)
      && f0>0.0 && c>0.0;
  const Real ghost=0.75*f0+0.5*c-0.25*f1;
  // A ten-percent local margin avoids a near-zero reconstructed ghost.
  const bool safe=std::isfinite(ghost) && f0>0.0 && c>0.0
      && ghost>=0.1*std::min(f0,c);
  return safe;
}
}  // namespace NRFLDFaceReconstruction

#endif  // UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_
