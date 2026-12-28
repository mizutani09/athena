//========================================================================================
//! \file calculate_radiation_face_states.cpp
//! \brief Reconstruct the scalar FLD closure used by HLLC on hydro faces.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../globals.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../reconstruct/reconstruction.hpp"
#include "fld.hpp"

namespace {
void ReconstructX1(Reconstruction *precon, int order, int k, int j, int il, int iu,
                   const AthenaArray<Real> &q, AthenaArray<Real> &ql,
                   AthenaArray<Real> &qr) {
  if (order == 1) precon->DonorCellX1(k, j, il, iu, q, ql, qr);
  else if (order == 2) precon->PiecewiseLinearX1(k, j, il, iu, q, ql, qr);
  else precon->PiecewiseParabolicX1(k, j, il, iu, q, ql, qr);
}

void ReconstructX2(Reconstruction *precon, int order, int k, int j, int il, int iu,
                   const AthenaArray<Real> &q, AthenaArray<Real> &ql,
                   AthenaArray<Real> &qr) {
  if (order == 1) precon->DonorCellX2(k, j, il, iu, q, ql, qr);
  else if (order == 2) precon->PiecewiseLinearX2(k, j, il, iu, q, ql, qr);
  else precon->PiecewiseParabolicX2(k, j, il, iu, q, ql, qr);
}

void ReconstructX3(Reconstruction *precon, int order, int k, int j, int il, int iu,
                   const AthenaArray<Real> &q, AthenaArray<Real> &ql,
                   AthenaArray<Real> &qr) {
  if (order == 1) precon->DonorCellX3(k, j, il, iu, q, ql, qr);
  else if (order == 2) precon->PiecewiseLinearX3(k, j, il, iu, q, ql, qr);
  else precon->PiecewiseParabolicX3(k, j, il, iu, q, ql, qr);
}

RadFLD::ClosureValues RequireClosure(const Real gradient, const Real opacity,
                                     const Real erad, const bool fixed,
                                     const char *context, const int k,
                                     const int j, const int i) {
  const RadFLD::ClosureValues closure =
      RadFLD::EvaluateClosure(gradient, opacity, erad, fixed);
  if (!closure.valid) {
    std::stringstream msg;
    msg << "### FATAL ERROR in FLD closure at " << context
        << " cell (k,j,i)=(" << k << "," << j << "," << i << ")"
        << ": gradient=" << gradient << " opacity=" << opacity
        << " Er=" << erad
        << ". Opacity and Er must be finite and non-negative;"
        << " fixed limiter with zero opacity and nonzero gradient is unsupported.\n";
    ATHENA_ERROR(msg);
  }
  return closure;
}

// Frozen-face trial: a single R_f is used to construct both coefficients.
// The two tangential derivatives are averages of left/right centered slopes.
RadFLD::ClosureValues DirectFaceClosure(MeshBlock *pmb,
    const AthenaArray<Real> &e, const AthenaArray<Real> &sigma,
    int dir, int k, int j, int i, bool fixed, bool normal_only) {
  int lk=k, lj=j, li=i;
  if (dir == X1DIR) --li;
  else if (dir == X2DIR) --lj;
  else --lk;
  const Real ef=0.5*(e(lk,lj,li)+e(k,j,i));
  const Real sf=0.5*(sigma(lk,lj,li)+sigma(k,j,i));
  const Real dx=pmb->pcoord->dx1f(i);
  const Real dy=pmb->pcoord->dx2f(j);
  const Real dz=pmb->pcoord->dx3f(k);
  Real gx=0.0, gy=0.0, gz=0.0;
  if (dir == X1DIR) gx=(e(k,j,i)-e(lk,lj,li))/dx;
  else if (!normal_only) gx=0.25*(e(k,j,i+1)-e(k,j,i-1)
                                   +e(lk,lj,li+1)-e(lk,lj,li-1))/dx;
  if (pmb->pmy_mesh->f2) {
    if (dir == X2DIR) gy=(e(k,j,i)-e(lk,lj,li))/dy;
    else if (!normal_only) gy=0.25*(e(k,j+1,i)-e(k,j-1,i)
                                     +e(lk,lj+1,li)-e(lk,lj-1,li))/dy;
  }
  if (pmb->pmy_mesh->f3) {
    if (dir == X3DIR) gz=(e(k,j,i)-e(lk,lj,li))/dz;
    else if (!normal_only) gz=0.25*(e(k+1,j,i)-e(k-1,j,i)
                                     +e(lk+1,lj,li)-e(lk-1,lj,li))/dz;
  }
  return RequireClosure(std::hypot(gx,std::hypot(gy,gz)),sf,ef,fixed,
                        "WOR238DirectFace",k,j,i);
}
}  // namespace

void FLD::PrepareOwnedRadiationCoefficients(AthenaArray<Real> &prim) {
  MeshBlock *pmb=pmy_block;
  if (wor238_face_method_ != 5) return;
  UpdateOpacity(pmb,u_rad,prim);
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        const Real idx=0.5/pmb->pcoord->dx1f(i);
        const Real gx=idx*(u_rad(k,j,i+1)-u_rad(k,j,i-1));
        const Real gy=pmb->pmy_mesh->f2
            ? 0.5*(u_rad(k,j+1,i)-u_rad(k,j-1,i))/pmb->pcoord->dx2f(j) : 0.0;
        const Real gz=pmb->pmy_mesh->f3
            ? 0.5*(u_rad(k+1,j,i)-u_rad(k-1,j,i))/pmb->pcoord->dx3f(k) : 0.0;
        const auto closure=RequireClosure(
            std::hypot(gx,std::hypot(gy,gz)),sigma_r(k,j,i),u_rad(k,j,i),
            fixed_flux_limiter,"PrepareOwnedRadiationCoefficients",k,j,i);
        wor238_owned_coeff_(0,k,j,i)=closure.lambda;
        wor238_owned_coeff_(1,k,j,i)=0.5*(3.0-closure.chi);
      }
    }
  }
}

void FLD::CalculateRadiationFaceStates(const int order) {
  MeshBlock *pmb = pmy_block;
  // Reconstruction is requested over [is-1,ie+1].  Donor-cell, PLM, and PPM
  // therefore require one, two, and three closure-state ghost layers,
  // respectively.  In particular PLM with the default NGHOST=2 must include
  // the outermost ghost cell at a MeshBlock boundary.
  const int stencil = (order <= 1) ? 1 : ((order == 2) ? 2 : 3);
  if (wor238_face_method_ == 2 && NGHOST < stencil+1) {
    std::stringstream msg;
    msg << "WOR-238 C requires an extra E_rad ghost layer";
    ATHENA_ERROR(msg);
  }
  const int il = pmb->is - stencil, iu = pmb->ie + stencil;
  const int jl = pmb->pmy_mesh->f2 ? pmb->js-stencil : pmb->js;
  const int ju = pmb->pmy_mesh->f2 ? pmb->je+stencil : pmb->je;
  const int kl = pmb->pmy_mesh->f3 ? pmb->ks-stencil : pmb->ks;
  const int ku = pmb->pmy_mesh->f3 ? pmb->ke+stencil : pmb->ke;

  // Check the complete reconstruction stencil before taking differences.
  // Otherwise a negative/non-finite neighbor could be hidden by a finite
  // face average and only appear much later in the Riemann solve.
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il; i <= iu; ++i) {
        if (!std::isfinite(u_rad(k,j,i)) || u_rad(k,j,i) < 0.0) {
          std::stringstream msg;
          msg << "### FATAL ERROR in FLD radiation energy" << std::endl
              << "Er at (k,j,i)=(" << k << "," << j << "," << i << ") is "
              << u_rad(k,j,i)
              << "; radiation energy must be finite and non-negative.\n";
          ATHENA_ERROR(msg);
        }
      }
    }
  }

  // Reconstruct a compact, internally consistent state.  In particular total
  // pressure is not reconstructed independently: HLLC forms p_gas+lambda*E
  // from the gas and radiation face states.
  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il; i <= iu; ++i) {
        if (wor238_face_method_ == 5) {
          rad_state_cc_(RadFLD::ERAD,k,j,i)=u_rad(k,j,i);
          rad_state_cc_(RadFLD::LAMBDA,k,j,i)=wor238_owned_coeff_(0,k,j,i);
          rad_state_cc_(RadFLD::ARAD,k,j,i)=wor238_owned_coeff_(1,k,j,i);
          continue;
        }
        const int im = std::max(i-1, 0);
        const int ip = std::min(i+1, pmb->ncells1-1);
        const int jm = std::max(j-1, 0);
        const int jp = std::min(j+1, pmb->ncells2-1);
        const int km = std::max(k-1, 0);
        const int kp = std::min(k+1, pmb->ncells3-1);
        const Real idx = ((ip-im == 2) ? 0.5 : 1.0) / pmb->pcoord->dx1f(i);
        const Real idy = ((jp-jm == 2) ? 0.5 : 1.0) / pmb->pcoord->dx2f(j);
        const Real idz = ((kp-km == 2) ? 0.5 : 1.0) / pmb->pcoord->dx3f(k);
        const Real gx = idx * (u_rad(k, j, ip) - u_rad(k, j, im));
        const Real gy = idy * (u_rad(k, jp, i) - u_rad(k, jm, i));
        const Real gz = idz * (u_rad(kp, j, i) - u_rad(km, j, i));
        const Real grad = std::hypot(gx, std::hypot(gy, gz));
        const Real erad = u_rad(k, j, i);
        const Real sigma = sigma_r(k, j, i);
        const RadFLD::ClosureValues closure = RequireClosure(
            grad, sigma, erad, fixed_flux_limiter, "CalculateRadiationFaceStates",
            k, j, i);
        const Real lambda = closure.lambda;
        const Real chi = closure.chi;
        const Real ar = 0.5*(3.0-chi);

        rad_state_cc_(RadFLD::ERAD, k, j, i) = erad;
        rad_state_cc_(RadFLD::LAMBDA, k, j, i) = lambda;
        rad_state_cc_(RadFLD::ARAD, k, j, i) = ar;
      }
    }
  }

  // x1 faces
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      ReconstructX1(pmb->precon, order, k, j, pmb->is - 1, pmb->ie + 1,
                    rad_state_cc_,
                    rad_statel_, rad_stater_);
      for (int i = pmb->is; i <= pmb->ie + 1; ++i) {
        for (int n = 0; n < RadFLD::NRAD_FACE_STATE; ++n) {
          rad_face_l[X1DIR](n, k, j, i) = rad_statel_(n, i);
          rad_face_r[X1DIR](n, k, j, i) = rad_stater_(n, i);
        }
        if (wor238_face_method_ == 3 || wor238_face_method_ == 4) {
          const auto face=DirectFaceClosure(pmb,u_rad,sigma_r,X1DIR,k,j,i,
                                            fixed_flux_limiter,wor238_face_method_==4);
          rad_face_l[X1DIR](RadFLD::LAMBDA,k,j,i)=face.lambda;
          rad_face_r[X1DIR](RadFLD::LAMBDA,k,j,i)=face.lambda;
          rad_face_l[X1DIR](RadFLD::ARAD,k,j,i)=0.5*(3.0-face.chi);
          rad_face_r[X1DIR](RadFLD::ARAD,k,j,i)=0.5*(3.0-face.chi);
        } else if (wor238_face_method_ == 1 ||
                   (wor238_face_method_ == 0 &&
                    (i == pmb->is || i == pmb->ie + 1))) {
          // A reconstructed closure in the neighboring ghost cell needs a
          // third radiation ghost layer. Use the two adjacent cell centers
          // instead, so both blocks construct the same second-order face value.
          for (int n = RadFLD::LAMBDA; n <= RadFLD::ARAD; ++n) {
            const Real face = 0.5*(rad_state_cc_(n, k, j, i-1)
                                   + rad_state_cc_(n, k, j, i));
            rad_face_l[X1DIR](n, k, j, i) = face;
            rad_face_r[X1DIR](n, k, j, i) = face;
          }
        }
      }
    }
  }

  // x2 faces
  if (pmb->pmy_mesh->f2) {
    for (int k = pmb->ks; k <= pmb->ke; ++k) {
      ReconstructX2(pmb->precon, order, k, pmb->js - 1,
                    pmb->is - 1, pmb->ie + 1,
                    rad_state_cc_, rad_statel_, rad_stater_);
      for (int j = pmb->js; j <= pmb->je + 1; ++j) {
        ReconstructX2(pmb->precon, order, k, j, pmb->is - 1, pmb->ie + 1,
                      rad_state_cc_, rad_statelb_, rad_stater_);
        for (int i = pmb->is; i <= pmb->ie; ++i) {
          for (int n = 0; n < RadFLD::NRAD_FACE_STATE; ++n) {
            rad_face_l[X2DIR](n, k, j, i) = rad_statel_(n, i);
            rad_face_r[X2DIR](n, k, j, i) = rad_stater_(n, i);
          }
          if (wor238_face_method_ == 3 || wor238_face_method_ == 4) {
            const auto face=DirectFaceClosure(pmb,u_rad,sigma_r,X2DIR,k,j,i,
                                              fixed_flux_limiter,wor238_face_method_==4);
            rad_face_l[X2DIR](RadFLD::LAMBDA,k,j,i)=face.lambda;
            rad_face_r[X2DIR](RadFLD::LAMBDA,k,j,i)=face.lambda;
            rad_face_l[X2DIR](RadFLD::ARAD,k,j,i)=0.5*(3.0-face.chi);
            rad_face_r[X2DIR](RadFLD::ARAD,k,j,i)=0.5*(3.0-face.chi);
          } else if (wor238_face_method_ == 1 ||
                     (wor238_face_method_ == 0 &&
                      (j == pmb->js || j == pmb->je + 1))) {
            for (int n = RadFLD::LAMBDA; n <= RadFLD::ARAD; ++n) {
              const Real face = 0.5*(rad_state_cc_(n, k, j-1, i)
                                     + rad_state_cc_(n, k, j, i));
              rad_face_l[X2DIR](n, k, j, i) = face;
              rad_face_r[X2DIR](n, k, j, i) = face;
            }
          }
        }
        rad_statel_.SwapAthenaArray(rad_statelb_);
      }
    }
  }

  // x3 faces
  if (pmb->pmy_mesh->f3) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      ReconstructX3(pmb->precon, order, pmb->ks - 1, j,
                    pmb->is - 1, pmb->ie + 1,
                    rad_state_cc_, rad_statel_, rad_stater_);
      for (int k = pmb->ks; k <= pmb->ke + 1; ++k) {
        ReconstructX3(pmb->precon, order, k, j, pmb->is - 1, pmb->ie + 1,
                      rad_state_cc_, rad_statelb_, rad_stater_);
        for (int i = pmb->is; i <= pmb->ie; ++i) {
          for (int n = 0; n < RadFLD::NRAD_FACE_STATE; ++n) {
            rad_face_l[X3DIR](n, k, j, i) = rad_statel_(n, i);
            rad_face_r[X3DIR](n, k, j, i) = rad_stater_(n, i);
          }
          if (wor238_face_method_ == 3 || wor238_face_method_ == 4) {
            const auto face=DirectFaceClosure(pmb,u_rad,sigma_r,X3DIR,k,j,i,
                                              fixed_flux_limiter,wor238_face_method_==4);
            rad_face_l[X3DIR](RadFLD::LAMBDA,k,j,i)=face.lambda;
            rad_face_r[X3DIR](RadFLD::LAMBDA,k,j,i)=face.lambda;
            rad_face_l[X3DIR](RadFLD::ARAD,k,j,i)=0.5*(3.0-face.chi);
            rad_face_r[X3DIR](RadFLD::ARAD,k,j,i)=0.5*(3.0-face.chi);
          } else if (wor238_face_method_ == 1 ||
                     (wor238_face_method_ == 0 &&
                      (k == pmb->ks || k == pmb->ke + 1))) {
            for (int n = RadFLD::LAMBDA; n <= RadFLD::ARAD; ++n) {
              const Real face = 0.5*(rad_state_cc_(n, k-1, j, i)
                                     + rad_state_cc_(n, k, j, i));
              rad_face_l[X3DIR](n, k, j, i) = face;
              rad_face_r[X3DIR](n, k, j, i) = face;
            }
          }
        }
        rad_statel_.SwapAthenaArray(rad_statelb_);
      }
    }
  }
  const char *dump_dir=std::getenv("WOR238_FACE_DUMP_DIR");
  if (dump_dir != nullptr && !wor238_face_dumped_) {
    std::ostringstream path;
    path << dump_dir << "/face_gid" << pmb->gid << ".csv";
    std::ofstream out(path.str());
    out << std::setprecision(17)
        << "gid,rank,cycle,time,method,order,dir,x,y,z,lambda_L,lambda_R,"
           "zeta_L,zeta_R,Er_L,Er_R\n";
    for (int dir=X1DIR; dir<=X3DIR; ++dir) {
      if (dir==X2DIR && !pmb->pmy_mesh->f2) continue;
      if (dir==X3DIR && !pmb->pmy_mesh->f3) continue;
      const int kend=pmb->ke+(dir==X3DIR);
      const int jend=pmb->je+(dir==X2DIR);
      const int iend=pmb->ie+(dir==X1DIR);
      for (int k=pmb->ks; k<=kend; ++k) {
        for (int j=pmb->js; j<=jend; ++j) {
          for (int i=pmb->is; i<=iend; ++i) {
            const Real x=(dir==X1DIR)?pmb->pcoord->x1f(i):pmb->pcoord->x1v(i);
            const Real y=(dir==X2DIR)?pmb->pcoord->x2f(j):pmb->pcoord->x2v(j);
            const Real z=(dir==X3DIR)?pmb->pcoord->x3f(k):pmb->pcoord->x3v(k);
            out << pmb->gid << ',' << Globals::my_rank << ','
                << pmb->pmy_mesh->ncycle << ',' << pmb->pmy_mesh->time << ','
                << wor238_face_method_ << ',' << order << ',' << dir << ','
                << x << ',' << y << ',' << z;
            for (int n=RadFLD::LAMBDA; n<=RadFLD::ARAD; ++n) {
              out << ',' << rad_face_l[dir](n,k,j,i)
                  << ',' << rad_face_r[dir](n,k,j,i);
            }
            out << ',' << rad_face_l[dir](RadFLD::ERAD,k,j,i)
                << ',' << rad_face_r[dir](RadFLD::ERAD,k,j,i) << '\n';
          }
        }
      }
    }
    std::ostringstream ghost_path;
    ghost_path << dump_dir << "/ghost_gid" << pmb->gid << ".csv";
    std::ofstream ghost(ghost_path.str());
    ghost << std::setprecision(17)
          << "gid,rank,cycle,time,order,i,j,k,x,y,z,depth,outside_axes,"
             "Er,sigma_R,lambda,zeta\n";
    const int ghost_jl=pmb->pmy_mesh->f2 ? pmb->js-NGHOST : pmb->js;
    const int ghost_ju=pmb->pmy_mesh->f2 ? pmb->je+NGHOST : pmb->je;
    const int ghost_kl=pmb->pmy_mesh->f3 ? pmb->ks-NGHOST : pmb->ks;
    const int ghost_ku=pmb->pmy_mesh->f3 ? pmb->ke+NGHOST : pmb->ke;
    for (int k=ghost_kl; k<=ghost_ku; ++k) {
      for (int j=ghost_jl; j<=ghost_ju; ++j) {
        for (int i=pmb->is-NGHOST; i<=pmb->ie+NGHOST; ++i) {
          const int di=std::max({pmb->is-i, i-pmb->ie, 0});
          const int dj=std::max({pmb->js-j, j-pmb->je, 0});
          const int dk=std::max({pmb->ks-k, k-pmb->ke, 0});
          ghost << pmb->gid << ',' << Globals::my_rank << ','
                << pmb->pmy_mesh->ncycle << ',' << pmb->pmy_mesh->time << ','
                << order << ',' << i << ',' << j << ',' << k << ','
                << pmb->pcoord->x1v(i) << ',' << pmb->pcoord->x2v(j) << ','
                << pmb->pcoord->x3v(k) << ','
                << std::max({di,dj,dk}) << ','
                << ((di>0)+(dj>0)+(dk>0)) << ','
                << u_rad(k,j,i) << ',' << sigma_r(k,j,i) << ',';
          if (std::max({di,dj,dk}) <= stencil) {
            ghost << rad_state_cc_(RadFLD::LAMBDA,k,j,i) << ','
                  << rad_state_cc_(RadFLD::ARAD,k,j,i);
          } else {
            ghost << ',';
          }
          ghost << '\n';
        }
      }
    }
    wor238_face_dumped_=true;
  }
}

Real FLD::RadiationSoundSpeedSquared(int k, int j, int i, int dir) const {
  MeshBlock *pmb = pmy_block;
  const Real gx = 0.5*(u_rad(k,j,i+1)-u_rad(k,j,i-1))/pmb->pcoord->dx1f(i);
  const Real gy = 0.5*(u_rad(k,j+1,i)-u_rad(k,j-1,i))/pmb->pcoord->dx2f(j);
  const Real gz = 0.5*(u_rad(k+1,j,i)-u_rad(k-1,j,i))/pmb->pcoord->dx3f(k);
  const Real grad = std::hypot(gx, std::hypot(gy, gz));
  const Real erad = u_rad(k,j,i);
  const RadFLD::ClosureValues closure = RequireClosure(
      grad, sigma_r(k,j,i), erad, fixed_flux_limiter,
      "RadiationSoundSpeedSquared", k, j, i);
  const Real lambda = closure.lambda;
  (void)dir;
  const Real p = std::max(lambda*erad, Real(0));
  const Real rho = std::max(pmb->phydro->w(IDN,k,j,i), static_cast<Real>(TINY_NUMBER));
  return std::max(lambda, Real(0))*(erad+p)/rho;
}
