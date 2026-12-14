#ifndef UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_
#define UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <tuple>

#include "../athena_arrays.hpp"
#include "../mesh/mesh.hpp"

namespace NRFLDFaceReconstruction {
inline bool QuadraticNormalTrial() {
  static const bool enabled=std::getenv("ATHENA_WOR216_QUADRATIC_NORMAL") != nullptr;
  return enabled;
}

inline bool GuardQuadraticNormalTrial() {
  static const bool enabled=QuadraticNormalTrial()
      && std::getenv("ATHENA_WOR216_GUARD_QUADRATIC_NORMAL") != nullptr;
  return enabled;
}

inline bool CoarseTangentTrial() {
  static const bool enabled=std::getenv("ATHENA_WOR216_COARSE_TANGENT") != nullptr;
  return enabled;
}

// Experimental convex, one-sided coarse-plane interpolation. This is not
// Feng's centered-slope little-Pi stencil; it is an affine-exact control with
// nonnegative ghost weights when the normal interpolation is linear.
inline bool PositiveCoarseTangentTrial() {
  static const bool enabled=
      std::getenv("ATHENA_WOR216_POSITIVE_COARSE_TANGENT") != nullptr;
  return enabled;
}

inline bool FengQIFPiTrial() {
  static const bool enabled=std::getenv("ATHENA_WOR216_FENG_QIF_PI") != nullptr;
  return enabled;
}

inline bool FengQIFLambdaTrial() {
  static const bool enabled=std::getenv("ATHENA_WOR216_FENG_QIF_LAMBDA") != nullptr;
  return enabled;
}

// Verification-only cell-average cubic-normal stencil: two coarse and two
// fine averages.  Requires the second coarse normal ghost layer (NGHOST>=2).
inline bool CubicNormalTrial() {
  static const bool enabled=std::getenv("ATHENA_WOR216_CUBIC_NORMAL") != nullptr;
  return enabled;
}

// Verification-only direct finite-volume face derivative from two coarse
// and two fine cell averages. The equivalent fine ghost is used solely to
// reuse the existing face coefficient and residual machinery.
inline bool DirectFaceTrial() {
  static const bool enabled=std::getenv("ATHENA_WOR216_DIRECT_FACE") != nullptr;
  return enabled;
}

inline bool HighOrderNormalTrial() {
  return QuadraticNormalTrial() || FengQIFPiTrial() || FengQIFLambdaTrial()
      || CubicNormalTrial() || DirectFaceTrial();
}

inline Real CoarseReference(const AthenaArray<Real> &coarse,
                           const MeshBlock *mb, int face,
                           int k, int j, int i);

// Literal point-value QIF Pi tangential interpolation from Feng Fig. 4(a),
// applied experimentally to NR-FLD cell averages. Not a production option.
inline Real FengQIFPiCoarseOffset(const AthenaArray<Real> &coarse,
                                 const MeshBlock *mb, int face,
                                 int k, int j, int i) {
  const int ck=mb->cks+(k-mb->ks)/2;
  const int cj=mb->cjs+(j-mb->js)/2;
  const int ci=mb->cis+(i-mb->is)/2;
  const int sk=((k-mb->ks)&1) ? 1 : -1;
  const int sj=((j-mb->js)&1) ? 1 : -1;
  const int si=((i-mb->is)&1) ? 1 : -1;
  auto weight=[](int offset, int sign)->Real {
    if (offset==0) return 15.0/16.0;
    return 1.0/32.0+sign*offset/8.0;
  };
  Real value=0.0;
  for (int a=-1;a<=1;++a)
    for (int b=-1;b<=1;++b) {
      if (face<2) {
        const int normal=(face==0 ? mb->cis-1 : mb->cie+1);
        value+=weight(a,sj)*weight(b,sk)*coarse(0,ck+b,cj+a,normal);
      } else if (face<4) {
        const int normal=(face==2 ? mb->cjs-1 : mb->cje+1);
        value+=weight(a,si)*weight(b,sk)*coarse(0,ck+b,normal,ci+a);
      } else {
        const int normal=(face==4 ? mb->cks-1 : mb->cke+1);
        value+=weight(a,si)*weight(b,sj)*coarse(0,normal,cj+b,ci+a);
      }
    }
  return value-CoarseReference(coarse,mb,face,k,j,i);
}

// Trial tensor-diagonal 3D extension of Feng's 2D QIF Lambda stencil.
// Transverse depth=2 can require two same-level ghost layers, including
// block-edge/corner neighbours. Do not enable it with NGHOST<2.
inline Real FengQIFLambdaFine(const AthenaArray<Real> &fine,
                              const MeshBlock *mb, int face,
                              int k, int j, int i, int depth) {
  const int sk=((k-mb->ks)&1) ? 1 : -1;
  const int sj=((j-mb->js)&1) ? 1 : -1;
  const int si=((i-mb->is)&1) ? 1 : -1;
  if (face<2) return fine(k+depth*sk,j+depth*sj,
                          i+(depth-1)*(face==0 ? 1 : -1));
  if (face<4) return fine(k+depth*sk,
                          j+(depth-1)*(face==2 ? 1 : -1),i+depth*si);
  return fine(k+(depth-1)*(face==4 ? 1 : -1),
              j+depth*sj,i+depth*si);
}

// Verification-only quadratic interpolation of a coarse cell average to
// the tangential center of one fine subface.  Opposite offsets sum to zero.
inline Real CoarseTangentialOffset(const AthenaArray<Real> &coarse,
                                  const MeshBlock *mb, int face,
                                  int k, int j, int i, int depth=1) {
  const int ck=mb->cks+(k-mb->ks)/2;
  const int cj=mb->cjs+(j-mb->js)/2;
  const int ci=mb->cis+(i-mb->is)/2;
  const int sk=((k-mb->ks)&1) ? 1 : -1;
  const int sj=((j-mb->js)&1) ? 1 : -1;
  const int si=((i-mb->is)&1) ? 1 : -1;
  if (depth==1 && PositiveCoarseTangentTrial()) {
    // Tensor product of 3/4 at the parent center and 1/4 at the adjacent
    // coarse center towards this fine subface. The coefficients sum to one.
    if (face<2) {
      const int n=(face==0 ? mb->cis-1 : mb->cie+1);
      const Real c=coarse(0,ck,cj,n);
      return (9.0*c+3.0*coarse(0,ck,cj+sj,n)
              +3.0*coarse(0,ck+sk,cj,n)
              +coarse(0,ck+sk,cj+sj,n))/16.0-c;
    }
    if (face<4) {
      const int n=(face==2 ? mb->cjs-1 : mb->cje+1);
      const Real c=coarse(0,ck,n,ci);
      return (9.0*c+3.0*coarse(0,ck,n,ci+si)
              +3.0*coarse(0,ck+sk,n,ci)
              +coarse(0,ck+sk,n,ci+si))/16.0-c;
    }
    const int n=(face==4 ? mb->cks-1 : mb->cke+1);
    const Real c=coarse(0,n,cj,ci);
    return (9.0*c+3.0*coarse(0,n,cj,ci+si)
            +3.0*coarse(0,n,cj+sj,ci)
            +coarse(0,n,cj+sj,ci+si))/16.0-c;
  }
  if (face < 2) {
    const int normal=(face==0 ? mb->cis-depth : mb->cie+depth);
    return sj*(coarse(0,ck,cj+1,normal)-coarse(0,ck,cj-1,normal))/8.0
         + sk*(coarse(0,ck+1,cj,normal)-coarse(0,ck-1,cj,normal))/8.0
         + sj*sk*(coarse(0,ck+1,cj+1,normal)-coarse(0,ck+1,cj-1,normal)
                 -coarse(0,ck-1,cj+1,normal)+coarse(0,ck-1,cj-1,normal))/64.0;
  }
  if (face < 4) {
    const int normal=(face==2 ? mb->cjs-depth : mb->cje+depth);
    return si*(coarse(0,ck,normal,ci+1)-coarse(0,ck,normal,ci-1))/8.0
         + sk*(coarse(0,ck+1,normal,ci)-coarse(0,ck-1,normal,ci))/8.0
         + si*sk*(coarse(0,ck+1,normal,ci+1)-coarse(0,ck+1,normal,ci-1)
                 -coarse(0,ck-1,normal,ci+1)+coarse(0,ck-1,normal,ci-1))/64.0;
  }
  const int normal=(face==4 ? mb->cks-depth : mb->cke+depth);
  return si*(coarse(0,normal,cj,ci+1)-coarse(0,normal,cj,ci-1))/8.0
       + sj*(coarse(0,normal,cj+1,ci)-coarse(0,normal,cj-1,ci))/8.0
       + si*sj*(coarse(0,normal,cj+1,ci+1)-coarse(0,normal,cj+1,ci-1)
               -coarse(0,normal,cj-1,ci+1)+coarse(0,normal,cj-1,ci-1))/64.0;
}

inline Real CubicSecondCoarseValue(const AthenaArray<Real> &coarse,
                                  const MeshBlock *mb, int face,
                                  int k, int j, int i) {
  const int ck=mb->cks+(k-mb->ks)/2;
  const int cj=mb->cjs+(j-mb->js)/2;
  const int ci=mb->cis+(i-mb->is)/2;
  Real value;
  if (face==0) value=coarse(0,ck,cj,mb->cis-2);
  else if (face==1) value=coarse(0,ck,cj,mb->cie+2);
  else if (face==2) value=coarse(0,ck,mb->cjs-2,ci);
  else if (face==3) value=coarse(0,ck,mb->cje+2,ci);
  else if (face==4) value=coarse(0,mb->cks-2,cj,ci);
  else value=coarse(0,mb->cke+2,cj,ci);
  return value+CoarseTangentialOffset(coarse,mb,face,k,j,i,2);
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

// The selection is made from the nonlinear base state also when `field` is
// a Krylov correction. This freezes the branch during one linear solve.
inline bool UseQuadraticNormalAtFace(const AthenaArray<Real> &base_fine,
                                   const AthenaArray<Real> &base_coarse,
                                   const MeshBlock *mb, int face,
                                   int k, int j, int i) {
  if (!GuardQuadraticNormalTrial()) return true;
  // Freeze the branch throughout all Newton and Krylov evaluations of one
  // timestep. Switching the stencil inside Newton produces a nonsmooth
  // residual and made the first pulse pilot stagnate after two steps.
  using Key=std::tuple<const MeshBlock*,int,int,int,int>;
  static int cached_cycle=-1;
  static std::map<Key,bool> use_high_by_face;
  static int trace_count=0;
  static int trace_cache_count=0;
  const int cycle=mb->pmy_mesh->ncycle;
  if (cycle!=cached_cycle) {
    if (std::getenv("ATHENA_WOR216_TRACE_GUARD") != nullptr)
      std::cerr << "[W216_GUARD_RESET] old_cycle=" << cached_cycle
                << " new_cycle=" << cycle << " cached_faces="
                << use_high_by_face.size() << " mesh_time="
                << mb->pmy_mesh->time << std::endl;
    use_high_by_face.clear();
    cached_cycle=cycle;
    trace_count=0;
    trace_cache_count=0;
  }
  const Key key(mb,face,k,j,i);
  const auto found=use_high_by_face.find(key);
  if (found!=use_high_by_face.end()) return found->second;
  const int ii=i+(face==0 ? 1 : face==1 ? -1 : 0);
  const int jj=j+(face==2 ? 1 : face==3 ? -1 : 0);
  const int kk=k+(face==4 ? 1 : face==5 ? -1 : 0);
  const Real f0=base_fine(0,k,j,i);
  const Real f1=base_fine(0,kk,jj,ii);
  const Real offset=CoarseTangentTrial()
      ? CoarseTangentialOffset(base_coarse,mb,face,k,j,i)
      : PositiveTangentialOffset(base_fine,base_fine,base_coarse,
                                 mb,face,k,j,i);
  const Real c=CoarseReference(base_coarse,mb,face,k,j,i)+offset;
  const Real ghost=0.75*f0+0.5*c-0.25*f1;
  // A ten-percent local margin avoids a near-zero reconstructed ghost.
  const bool safe=std::isfinite(ghost) && f0>0.0 && c>0.0
      && ghost>=0.1*std::min(f0,c);
  if (std::getenv("ATHENA_WOR216_TRACE_GUARD") != nullptr && trace_count<2) {
    std::cerr << "[W216_GUARD_FIRST] cycle=" << cycle << " mesh_time="
              << mb->pmy_mesh->time << " gid=" << mb->gid
              << " face=" << face << " cell=" << k << "," << j << "," << i
              << " f0=" << f0 << " c=" << c << " ghost=" << ghost
              << " high=" << safe << std::endl;
    ++trace_count;
  }
  // Diagnostic ablation only. The static-mesh startup invokes this function
  // before either the fine or coarse radiation data are initialized. Do not
  // let those zero placeholders freeze the first physical step with this flag.
  if (std::getenv("ATHENA_WOR216_SKIP_ZERO_GUARD_CACHE") != nullptr
      && cycle==0 && (!(f0>0.0) || !(c>0.0)))
    return false;
  if (std::getenv("ATHENA_WOR216_TRACE_GUARD") != nullptr
      && trace_cache_count<2) {
    std::cerr << "[W216_GUARD_CACHE] cycle=" << cycle << " gid=" << mb->gid
              << " face=" << face << " f0=" << f0 << " c=" << c
              << " ghost=" << ghost << " high=" << safe << std::endl;
    ++trace_cache_count;
  }
  use_high_by_face.emplace(key,safe);
  return safe;
}
}  // namespace NRFLDFaceReconstruction

#endif  // UTILS_NRFLD_FACE_RECONSTRUCTION_HPP_
