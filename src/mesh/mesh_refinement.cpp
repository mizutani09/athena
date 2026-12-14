//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file mesh_refinement.cpp
//! \brief implements functions for static/adaptive mesh refinement

// C headers

// C++ headers
#include <algorithm>   // max()
#include <cmath>
#include <cstring>     // strcmp()
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>  // runtime_error
#include <string>
#include <tuple>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../globals.hpp"
#include "../hydro/hydro.hpp"
#include "../parameter_input.hpp"
#include "mesh.hpp"
#include "mesh_refinement.hpp"

namespace {

// Directional derivative of minmod(bm, bp), with its branch selected solely
// from the base-state slopes.  The equal-slope case uses the symmetric member
// of the generalized derivative; every branch is linear in (dm, dp).
inline Real MinmodTangent(Real bm, Real bp, Real dm, Real dp) {
  // Avoid bm*bp: very small same-sign slopes can underflow to zero, while
  // very large slopes can overflow even though only their signs are needed.
  if (bm == 0.0 || bp == 0.0 || ((bm > 0.0) != (bp > 0.0))) return 0.0;
  const Real abm = std::abs(bm);
  const Real abp = std::abs(bp);
  if (abm < abp) return dm;
  if (abp < abm) return dp;
  return 0.5*(dm + dp);
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn MeshRefinement::MeshRefinement(MeshBlock *pmb, ParameterInput *pin)
//! \brief constructor

MeshRefinement::MeshRefinement(MeshBlock *pmb, ParameterInput *pin) :
    pmy_block_(pmb), deref_count_(0),
    deref_threshold_(pin->GetOrAddInteger("mesh", "derefine_count", 10)),
    mhd_refine_thermal_energy_(
        std::getenv("ATHENA_AMR_MHD_THERMAL_REMAP") != nullptr
        || std::getenv("ATHENA_AMR_MHD_CONSERVE") != nullptr),
    AMRFlag_(pmb->pmy_mesh->AMRFlag_) {
  // Create coarse mesh object for parent grid
  if (std::strcmp(COORDINATE_SYSTEM, "cartesian") == 0) {
    pcoarsec = new Cartesian(pmb, pin, true);
  } else if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    pcoarsec = new Cylindrical(pmb, pin, true);
  } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
    pcoarsec = new SphericalPolar(pmb, pin, true);
  } else if (std::strcmp(COORDINATE_SYSTEM, "minkowski") == 0) {
    pcoarsec = new Minkowski(pmb, pin, true);
  } else if (std::strcmp(COORDINATE_SYSTEM, "schwarzschild") == 0) {
    pcoarsec = new Schwarzschild(pmb, pin, true);
  } else if (std::strcmp(COORDINATE_SYSTEM, "kerr-schild") == 0) {
    pcoarsec = new KerrSchild(pmb, pin, true);
  } else if (std::strcmp(COORDINATE_SYSTEM, "gr_user") == 0) {
    pcoarsec = new GRUser(pmb, pin, true);
  }

  if (NGHOST % 2) {
    std::stringstream msg;
    msg << "### FATAL ERROR in MeshRefinement constructor" << std::endl
        << "Selected --nghost=" << NGHOST << " is incompatible with mesh refinement.\n"
        << "Reconfigure with an even number of ghost cells " << std::endl;
    ATHENA_ERROR(msg);
  }
  int qx1;
  int nc1 = pmb->ncells1;

  // In curvilinear grids, prolongation of shared face-centered fields requires face
  // area arrays, these are longer than the arrays used in the prolongation of internal
  // face fields
  if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0 ||
      std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    fluxinterp_ = true;
  } else {
    fluxinterp_ = false;
  }

  if (fluxinterp_) {
    qx1 = 2;
  } else {
    qx1 = 1;
  }
  fvol_[0][0].NewAthenaArray(nc1);
  fvol_[0][1].NewAthenaArray(nc1);
  fvol_[1][0].NewAthenaArray(nc1);
  fvol_[1][1].NewAthenaArray(nc1);
  sarea_x1_[0][0].NewAthenaArray(nc1+qx1);
  sarea_x1_[0][1].NewAthenaArray(nc1+qx1);
  sarea_x1_[1][0].NewAthenaArray(nc1+qx1);
  sarea_x1_[1][1].NewAthenaArray(nc1+qx1);
  sarea_x2_[0][0].NewAthenaArray(nc1);
  sarea_x2_[0][1].NewAthenaArray(nc1);
  sarea_x2_[0][2].NewAthenaArray(nc1);
  sarea_x2_[1][0].NewAthenaArray(nc1);
  sarea_x2_[1][1].NewAthenaArray(nc1);
  sarea_x2_[1][2].NewAthenaArray(nc1);
  sarea_x3_[0][0].NewAthenaArray(nc1);
  sarea_x3_[0][1].NewAthenaArray(nc1);
  sarea_x3_[1][0].NewAthenaArray(nc1);
  sarea_x3_[1][1].NewAthenaArray(nc1);
  sarea_x3_[2][0].NewAthenaArray(nc1);
  sarea_x3_[2][1].NewAthenaArray(nc1);

  // Create coarse area arrays used in prolongation of shared face-centered fields in
  // curvilinear grids
  if (fluxinterp_) {
    csarea_x1_.NewAthenaArray(nc1);
    csarea_x2_.NewAthenaArray(nc1);
    csarea_x3_.NewAthenaArray(nc1);
  }

  // KGF: probably don't need to preallocate space for pointers in these vectors
  pvars_cc_.reserve(3);
  pvars_fc_.reserve(3);
}


//----------------------------------------------------------------------------------------
//! \fn MeshRefinement::~MeshRefinement()
//! \brief destructor

MeshRefinement::~MeshRefinement() {
  delete pcoarsec;
}

// Restore the prolonged parent thermal energy after independently prolonging
// conserved hydro variables and face-centered B onto a newly refined block.
// This is opt-in: the change in resolved subcell kinetic/magnetic energy can
// change the volume-integrated total energy, which must be audited separately.
void MeshRefinement::ReconcileMhdThermalEnergyAfterRefinement() {
#if MAGNETIC_FIELDS_ENABLED
  if (!mhd_refine_thermal_energy_) return;
  MeshBlock *pmb = pmy_block_;
  Hydro *ph = pmb->phydro;
  Field *pf = pmb->pfield;
  AthenaArray<Real> &cu = ph->coarse_cons_;
  AthenaArray<Real> &fu = ph->u;
  const int f2 = (pmb->block_size.nx2 > 1) ? 1 : 0;
  const int f3 = (pmb->block_size.nx3 > 1) ? 1 : 0;
  const int il = pmb->cis-1, iu = pmb->cie+1;
  const int jl = pmb->cjs-f2, ju = pmb->cje+f2;
  const int kl = pmb->cks-f3, ku = pmb->cke+f3;
  pf->CalculateCellCenteredField(pf->coarse_b_, pf->coarse_bcc_,
                                 pcoarsec, il, iu, jl, ju, kl, ku);
  AthenaArray<Real> ce(1,pmb->ncc3,pmb->ncc2,pmb->ncc1);
  AthenaArray<Real> fe(1,pmb->ncells3,pmb->ncells2,pmb->ncells1);
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int i=il; i<=iu; ++i) {
        const Real rho = cu(IDN,k,j,i);
        if (!(rho > 0.0)) {
          std::stringstream msg;
          msg << "### FATAL ERROR: nonpositive coarse density in MHD AMR remap";
          ATHENA_ERROR(msg);
        }
        const Real kin = 0.5*(SQR(cu(IM1,k,j,i))+SQR(cu(IM2,k,j,i))
                              +SQR(cu(IM3,k,j,i)))/rho;
        const Real mag = 0.5*(SQR(pf->coarse_bcc_(IB1,k,j,i))
                              +SQR(pf->coarse_bcc_(IB2,k,j,i))
                              +SQR(pf->coarse_bcc_(IB3,k,j,i)));
        ce(0,k,j,i) = cu(IEN,k,j,i)-kin-mag;
      }
    }
  }
  ProlongateCellCenteredValues(ce,fe,0,0,pmb->cis,pmb->cie,
                               pmb->cjs,pmb->cje,pmb->cks,pmb->cke);
  pf->CalculateCellCenteredField(pf->b,pf->bcc,pmb->pcoord,
                                 pmb->is,pmb->ie,pmb->js,pmb->je,pmb->ks,pmb->ke);
  if (std::getenv("ATHENA_AMR_MHD_CONSERVE") != nullptr) {
    if (std::strcmp(COORDINATE_SYSTEM,"cartesian")!=0) {
      std::stringstream msg;
      msg << "### FATAL ERROR: conservative MHD remap currently requires Cartesian geometry";
      ATHENA_ERROR(msg);
    }
    const char *floor_env=std::getenv("ATHENA_AMR_MHD_MIN_T");
    char *floor_end=nullptr;
    const Real floor_t=(floor_env != nullptr) ? std::strtod(floor_env,&floor_end) : 0.0;
    if (!(floor_t >= 0.0) || !std::isfinite(floor_t)
        || (floor_env != nullptr && (floor_end==floor_env || *floor_end!='\0'))) {
      std::stringstream msg;
      msg << "### FATAL ERROR: invalid ATHENA_AMR_MHD_MIN_T";
      ATHENA_ERROR(msg);
    }
    Real net_delta=0.0, required_injection=0.0;
    int repaired_groups=0, injected_groups=0, constrained_cells=0;
    const int n2=(pmb->block_size.nx2>1) ? 2 : 1;
    const int n3=(pmb->block_size.nx3>1) ? 2 : 1;
    const int children=2*n2*n3;
    for (int ck=pmb->cks; ck<=pmb->cke; ++ck) {
      for (int cj=pmb->cjs; cj<=pmb->cje; ++cj) {
        for (int ci=pmb->cis; ci<=pmb->cie; ++ci) {
          int fi[8],fj[8],fk[8];
          Real target[8],lower[8],kin[8],mag[8];
          Real gas_budget=0.0, lower_sum=0.0;
          bool needs_repair=false;
          int n=0;
          for (int dk=0; dk<n3; ++dk) for (int dj=0; dj<n2; ++dj)
            for (int di=0; di<2; ++di,++n) {
              const int k=pmb->ks+2*(ck-pmb->cks)+dk;
              const int j=pmb->js+2*(cj-pmb->cjs)+dj;
              const int i=pmb->is+2*(ci-pmb->cis)+di;
              fk[n]=k; fj[n]=j; fi[n]=i;
              const Real rho=fu(IDN,k,j,i);
              if (!(rho>0.0) || !std::isfinite(rho)) {
                std::stringstream msg;
                msg << "### FATAL ERROR: invalid refined density in MHD AMR remap";
                ATHENA_ERROR(msg);
              }
              const Real m1=fu(IM1,k,j,i),m2=fu(IM2,k,j,i);
              const Real m3=fu(IM3,k,j,i);
              kin[n]=0.5*(SQR(m1)+SQR(m2)+SQR(m3))/rho;
              mag[n]=0.5*(SQR(pf->bcc(IB1,k,j,i))
                          +SQR(pf->bcc(IB2,k,j,i))
                          +SQR(pf->bcc(IB3,k,j,i)));
              target[n]=fe(0,k,j,i);
              if (!std::isfinite(target[n])) {
                std::stringstream msg;
                msg << "### FATAL ERROR: invalid thermal target in MHD AMR remap";
                ATHENA_ERROR(msg);
              }
              lower[n]=8.0*std::numeric_limits<Real>::epsilon()
                       *(std::abs(kin[n])+std::abs(mag[n])+1.0);
#if EOS_TABLE_ENABLED
              if (floor_t>0.0) lower[n]=std::max(lower[n],
                                      pmb->peos->EgasFromRhoT(rho,floor_t));
#endif
              const Real old_gas=fu(IEN,k,j,i)-kin[n]-mag[n];
              gas_budget+=old_gas;
              lower_sum+=lower[n];
              if (old_gas<lower[n]) needs_repair=true;
            }
          if (!needs_repair) continue;
          ++repaired_groups;
          if (gas_budget<lower_sum) {
            required_injection+=lower_sum-gas_budget;
            gas_budget=lower_sum;
            ++injected_groups;
          }
          bool free_cell[8]={true,true,true,true,true,true,true,true};
          Real remaining=gas_budget;
          Real adjusted[8]={};
          for (int sweep=0; sweep<children; ++sweep) {
            Real target_sum=0.0;
            int free_count=0;
            for (int q=0; q<children; ++q) if (free_cell[q]) {
              target_sum+=target[q];
              ++free_count;
            }
            if (free_count==0) break;
            const Real shift=(target_sum-remaining)/free_count;
            bool clipped=false;
            for (int q=0; q<children; ++q)
              if (free_cell[q] && target[q]-shift<lower[q]) {
              adjusted[q]=lower[q];
              remaining-=lower[q];
              free_cell[q]=false;
              clipped=true;
              ++constrained_cells;
            }
            if (!clipped) {
              for (int q=0; q<children; ++q) if (free_cell[q])
                adjusted[q]=target[q]-shift;
              break;
            }
          }
          for (int q=0; q<children; ++q) {
            const Real replacement=adjusted[q]+kin[q]+mag[q];
            net_delta+=replacement-fu(IEN,fk[q],fj[q],fi[q]);
            fu(IEN,fk[q],fj[q],fi[q])=replacement;
          }
        }
      }
    }
    if (std::getenv("ATHENA_AMR_MHD_REMAP_TRACE") != nullptr) {
      std::cout << "[AMR_MHD_CONSERVATIVE_REMAP] cycle=" << pmb->pmy_mesh->ncycle
                << " gid=" << pmb->gid << " repaired_groups=" << repaired_groups
                << " constrained_cells=" << constrained_cells
                << " injected_groups=" << injected_groups
                << " required_injection_density_sum=" << required_injection
                << " net_energy_density_delta=" << net_delta << std::endl;
    }
    return;
  }
  Real delta_sum=0.0;
  int old_nonpositive=0;
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        const Real rho = fu(IDN,k,j,i);
        const Real gas = fe(0,k,j,i);
        if (!(rho > 0.0) || !(gas > 0.0) || !std::isfinite(gas)) {
          std::stringstream msg;
          msg << "### FATAL ERROR: invalid gas energy in MHD AMR remap"
              << " cycle=" << pmb->pmy_mesh->ncycle << " gid=" << pmb->gid
              << " kji=" << k << "," << j << "," << i
              << " rho=" << rho << " egas=" << gas;
          ATHENA_ERROR(msg);
        }
        const Real kin = 0.5*(SQR(fu(IM1,k,j,i))+SQR(fu(IM2,k,j,i))
                              +SQR(fu(IM3,k,j,i)))/rho;
        const Real mag = 0.5*(SQR(pf->bcc(IB1,k,j,i))
                              +SQR(pf->bcc(IB2,k,j,i))
                              +SQR(pf->bcc(IB3,k,j,i)));
        const Real old_gas = fu(IEN,k,j,i)-kin-mag;
        if (!(old_gas > 0.0)) ++old_nonpositive;
        const Real target = gas+kin+mag;
        delta_sum += target-fu(IEN,k,j,i);
        fu(IEN,k,j,i) = target;
      }
    }
  }
  if (std::getenv("ATHENA_AMR_MHD_REMAP_TRACE") != nullptr) {
    std::cout << "[AMR_MHD_THERMAL_REMAP] cycle=" << pmb->pmy_mesh->ncycle
              << " gid=" << pmb->gid << " old_nonpositive=" << old_nonpositive
              << " summed_energy_density_delta=" << delta_sum << std::endl;
  }
#endif
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::RestrictCellCenteredValues(const AthenaArray<Real> &fine,
//!                          AthenaArray<Real> &coarse, int sn, int en,
//!                          int csi, int cei, int csj, int cej, int csk, int cek)
//! \brief restrict cell centered values

void MeshRefinement::RestrictCellCenteredValues(
    const AthenaArray<Real> &fine, AthenaArray<Real> &coarse, int sn, int en,
    int csi, int cei, int csj, int cej, int csk, int cek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  int si = (csi - pmb->cis)*2 + pmb->is, ei = (cei - pmb->cis)*2 + pmb->is + 1;

  // store the restricted data in the prolongation buffer for later use
  if (pmb->block_size.nx3>1) { // 3D
    for (int n=sn; n<=en; ++n) {
      for (int ck=csk; ck<=cek; ck++) {
        int k = (ck - pmb->cks)*2 + pmb->ks;
        for (int cj=csj; cj<=cej; cj++) {
          int j = (cj - pmb->cjs)*2 + pmb->js;
          pco->CellVolume(k,j,si,ei,fvol_[0][0]);
          pco->CellVolume(k,j+1,si,ei,fvol_[0][1]);
          pco->CellVolume(k+1,j,si,ei,fvol_[1][0]);
          pco->CellVolume(k+1,j+1,si,ei,fvol_[1][1]);
          for (int ci=csi; ci<=cei; ci++) {
            int i = (ci - pmb->cis)*2 + pmb->is;
            // KGF: add the off-centered quantities first to preserve FP symmetry
            Real tvol = ((fvol_[0][0](i) + fvol_[0][1](i))
                         + (fvol_[0][0](i+1) + fvol_[0][1](i+1)))
                        + ((fvol_[1][0](i) + fvol_[1][1](i))
                           + (fvol_[1][0](i+1) + fvol_[1][1](i+1)));
            // KGF: add the off-centered quantities first to preserve FP symmetry
            coarse(n,ck,cj,ci) =
                (((fine(n,k  ,j  ,i)*fvol_[0][0](i) + fine(n,k  ,j+1,i)*fvol_[0][1](i))
                  + (fine(n,k  ,j  ,i+1)*fvol_[0][0](i+1) +
                     fine(n,k  ,j+1,i+1)*fvol_[0][1](i+1)))
                 + ((fine(n,k+1,j  ,i)*fvol_[1][0](i) + fine(n,k+1,j+1,i)*fvol_[1][1](i))
                    + (fine(n,k+1,j  ,i+1)*fvol_[1][0](i+1) +
                       fine(n,k+1,j+1,i+1)*fvol_[1][1](i+1)))) / tvol;
          }
        }
      }
    }
  } else if (pmb->block_size.nx2>1) { // 2D
    for (int n=sn; n<=en; ++n) {
      for (int cj=csj; cj<=cej; cj++) {
        int j = (cj - pmb->cjs)*2 + pmb->js;
        pco->CellVolume(0,j  ,si,ei,fvol_[0][0]);
        pco->CellVolume(0,j+1,si,ei,fvol_[0][1]);
        for (int ci=csi; ci<=cei; ci++) {
          int i = (ci - pmb->cis)*2 + pmb->is;
          // KGF: add the off-centered quantities first to preserve FP symmetry
          Real tvol = (fvol_[0][0](i) + fvol_[0][1](i)) +
                      (fvol_[0][0](i+1) + fvol_[0][1](i+1));

          // KGF: add the off-centered quantities first to preserve FP symmetry
          coarse(n,0,cj,ci) =
              ((fine(n,0,j  ,i)*fvol_[0][0](i) + fine(n,0,j+1,i)*fvol_[0][1](i))
               + (fine(n,0,j ,i+1)*fvol_[0][0](i+1) + fine(n,0,j+1,i+1)*fvol_[0][1](i+1)))
              /tvol;
        }
      }
    }
  } else { // 1D
    int j = pmb->js, cj = pmb->cjs, k = pmb->ks, ck = pmb->cks;
    for (int n=sn; n<=en; ++n) {
      pco->CellVolume(k,j,si,ei,fvol_[0][0]);
      for (int ci=csi; ci<=cei; ci++) {
        int i = (ci - pmb->cis)*2 + pmb->is;
        Real tvol = fvol_[0][0](i) + fvol_[0][0](i+1);
        coarse(n,ck,cj,ci)
            = (fine(n,k,j,i)*fvol_[0][0](i) + fine(n,k,j,i+1)*fvol_[0][0](i+1))/tvol;
      }
    }
  }
}


// over load function  for radiation variables

void MeshRefinement::RestrictCellCenteredValues(
    const AthenaArray<Real> &fine, AthenaArray<Real> &coarse, int array_order,
    int sn, int en, int csi, int cei, int csj, int cej, int csk, int cek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  int si = (csi - pmb->cis)*2 + pmb->is, ei = (cei - pmb->cis)*2 + pmb->is + 1;

  // reverse order for radiation variables
  if (array_order < 0) {
    // store the restricted data in the prolongation buffer for later use
    if (pmb->block_size.nx3>1) { // 3D
      for (int ck=csk; ck<=cek; ck++) {
        int k = (ck - pmb->cks)*2 + pmb->ks;
        for (int cj=csj; cj<=cej; cj++) {
          int j = (cj - pmb->cjs)*2 + pmb->js;
          pco->CellVolume(k,j,si,ei,fvol_[0][0]);
          pco->CellVolume(k,j+1,si,ei,fvol_[0][1]);
          pco->CellVolume(k+1,j,si,ei,fvol_[1][0]);
          pco->CellVolume(k+1,j+1,si,ei,fvol_[1][1]);
          for (int ci=csi; ci<=cei; ci++) {
            int i = (ci - pmb->cis)*2 + pmb->is;
            Real tvol = ((fvol_[0][0](i) + fvol_[0][1](i))
                      + (fvol_[0][0](i+1) + fvol_[0][1](i+1)))
                      + ((fvol_[1][0](i) + fvol_[1][1](i))
                      + (fvol_[1][0](i+1) + fvol_[1][1](i+1)));

            for (int n=sn; n<=en; ++n) {
              // KGF: add the off-centered quantities first to preserve FP symmetry
              // KGF: add the off-centered quantities first to preserve FP symmetry
              coarse(ck,cj,ci,n) =
                  (((fine(k  ,j  ,i,n)*fvol_[0][0](i) + fine(k  ,j+1,i,n)*fvol_[0][1](i))
                    + (fine(k  ,j  ,i+1,n)*fvol_[0][0](i+1) +
                       fine(k  ,j+1,i+1,n)*fvol_[0][1](i+1)))
                   + ((fine(k+1,j  ,i,n)*fvol_[1][0](i)
                       + fine(k+1,j+1,i,n)*fvol_[1][1](i))
                      + (fine(k+1,j  ,i+1,n)*fvol_[1][0](i+1) +
                         fine(k+1,j+1,i+1,n)*fvol_[1][1](i+1)))) / tvol;
            }
          }// end i
        }
      }
    } else if (pmb->block_size.nx2>1) { // 2D
      for (int cj=csj; cj<=cej; cj++) {
        int j = (cj - pmb->cjs)*2 + pmb->js;
        pco->CellVolume(0,j  ,si,ei,fvol_[0][0]);
        pco->CellVolume(0,j+1,si,ei,fvol_[0][1]);
        for (int ci=csi; ci<=cei; ci++) {
          int i = (ci - pmb->cis)*2 + pmb->is;
            // KGF: add the off-centered quantities first to preserve FP symmetry
          Real tvol = (fvol_[0][0](i) + fvol_[0][1](i)) +
                        (fvol_[0][0](i+1) + fvol_[0][1](i+1));
          for (int n=sn; n<=en; ++n) {
            // KGF: add the off-centered quantities first to preserve FP symmetry
            coarse(0,cj,ci,n) =
                ((fine(0,j  ,i,n)*fvol_[0][0](i) + fine(0,j+1,i,n)*fvol_[0][1](i))
                 + (fine(0,j ,i+1,n)*fvol_[0][0](i+1)
                    + fine(0,j+1,i+1,n)*fvol_[0][1](i+1)))
                /tvol;
          }
        }
      }
    } else { // 1D
      int j = pmb->js, cj = pmb->cjs, k = pmb->ks, ck = pmb->cks;

      pco->CellVolume(k,j,si,ei,fvol_[0][0]);
      for (int ci=csi; ci<=cei; ci++) {
        int i = (ci - pmb->cis)*2 + pmb->is;
        Real tvol = fvol_[0][0](i) + fvol_[0][0](i+1);
        for (int n=sn; n<=en; ++n) {
          coarse(ck,cj,ci,n)
              = (fine(k,j,i,n)*fvol_[0][0](i) + fine(k,j,i+1,n)*fvol_[0][0](i+1))/tvol;
        }
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::RestrictFieldX1(const AthenaArray<Real> &fine
//!     AthenaArray<Real> &coarse, int csi, int cei, int csj, int cej, int csk, int cek)
//! \brief restrict the x1 field data and set them into the coarse buffer

void MeshRefinement::RestrictFieldX1(
    const AthenaArray<Real> &fine, AthenaArray<Real> &coarse,
    int csi, int cei, int csj, int cej, int csk, int cek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  int si = (csi - pmb->cis)*2 + pmb->is, ei = (cei - pmb->cis)*2 + pmb->is;

  // store the restricted data in the prolongation buffer for later use
  if (pmb->block_size.nx3>1) { // 3D
    for (int ck=csk; ck<=cek; ck++) {
      int k = (ck - pmb->cks)*2 + pmb->ks;
      for (int cj=csj; cj<=cej; cj++) {
        int j = (cj - pmb->cjs)*2 + pmb->js;
        pco->Face1Area(k,   j,   si, ei, sarea_x1_[0][0]);
        pco->Face1Area(k,   j+1, si, ei, sarea_x1_[0][1]);
        pco->Face1Area(k+1, j,   si, ei, sarea_x1_[1][0]);
        pco->Face1Area(k+1, j+1, si, ei, sarea_x1_[1][1]);
        for (int ci=csi; ci<=cei; ci++) {
          int i = (ci - pmb->cis)*2 + pmb->is;
          Real tarea = sarea_x1_[0][0](i) + sarea_x1_[0][1](i) +
                       sarea_x1_[1][0](i) + sarea_x1_[1][1](i);
          coarse(ck,cj,ci) =
              (fine(k  ,j,i)*sarea_x1_[0][0](i) + fine(k  ,j+1,i)*sarea_x1_[0][1](i)
               + fine(k+1,j,i)*sarea_x1_[1][0](i) + fine(k+1,j+1,i)*sarea_x1_[1][1](i)
               )/tarea;
        }
      }
    }
  } else if (pmb->block_size.nx2>1) { // 2D
    int k = pmb->ks;
    for (int cj=csj; cj<=cej; cj++) {
      int j = (cj - pmb->cjs)*2 + pmb->js;
      pco->Face1Area(k,  j,   si, ei, sarea_x1_[0][0]);
      pco->Face1Area(k,  j+1, si, ei, sarea_x1_[0][1]);
      for (int ci=csi; ci<=cei; ci++) {
        int i = (ci - pmb->cis)*2 + pmb->is;
        Real tarea = sarea_x1_[0][0](i) + sarea_x1_[0][1](i);
        coarse(csk,cj,ci) =
            (fine(k,j,i)*sarea_x1_[0][0](i) + fine(k,j+1,i)*sarea_x1_[0][1](i))/tarea;
      }
    }
  } else { // 1D - no restriction, just copy
    for (int ci=csi; ci<=cei; ci++) {
      int i = (ci - pmb->cis)*2 + pmb->is;
      coarse(csk,csj,ci) = fine(pmb->ks,pmb->js,i);
    }
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::RestrictFieldX2(const AthenaArray<Real> &fine
//!     AthenaArray<Real> &coarse, int csi, int cei, int csj, int cej, int csk, int cek)
//! \brief restrict the x2 field data and set them into the coarse buffer

void MeshRefinement::RestrictFieldX2(
    const AthenaArray<Real> &fine, AthenaArray<Real> &coarse,
    int csi, int cei, int csj, int cej, int csk, int cek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  int si = (csi - pmb->cis)*2 + pmb->is, ei = (cei - pmb->cis)*2 + pmb->is + 1;

  // store the restricted data in the prolongation buffer for later use
  if (pmb->block_size.nx3>1) { // 3D
    for (int ck=csk; ck<=cek; ck++) {
      int k = (ck - pmb->cks)*2 + pmb->ks;
      for (int cj=csj; cj<=cej; cj++) {
        int j = (cj - pmb->cjs)*2 + pmb->js;
        bool pole = pco->IsPole(j);
        if (!pole) {
          pco->Face2Area(k,   j,  si, ei, sarea_x2_[0][0]);
          pco->Face2Area(k+1, j,  si, ei, sarea_x2_[1][0]);
        } else {
          for (int ci = csi; ci <= cei; ++ci) {
            int i = (ci - pmb->cis) * 2 + pmb->is;
            sarea_x2_[0][0](i) = pco->dx1f(i);
            sarea_x2_[1][0](i) = pco->dx1f(i);
          }
        }
        for (int ci=csi; ci<=cei; ci++) {
          int i = (ci - pmb->cis)*2 + pmb->is;
          Real tarea = sarea_x2_[0][0](i) + sarea_x2_[0][0](i+1) +
                       sarea_x2_[1][0](i) + sarea_x2_[1][0](i+1);
          coarse(ck,cj,ci) =
              (fine(k  ,j,i)*sarea_x2_[0][0](i) + fine(k  ,j,i+1)*sarea_x2_[0][0](i+1)
               +fine(k+1,j,i)*sarea_x2_[1][0](i) + fine(k+1,j,i+1)*sarea_x2_[1][0](i+1))
              /tarea;
        }
      }
    }
  } else if (pmb->block_size.nx2>1) { // 2D
    int k = pmb->ks;
    for (int cj=csj; cj<=cej; cj++) {
      int j = (cj - pmb->cjs)*2 + pmb->js;
      bool pole = pco->IsPole(j);
      if (!pole) {
        pco->Face2Area(k, j, si, ei, sarea_x2_[0][0]);
      } else {
        for (int ci = csi; ci <= cei; ++ci) {
          int i = (ci - pmb->cis) * 2 + pmb->is;
          sarea_x2_[0][0](i) = pco->dx1f(i);
        }
      }
      for (int ci=csi; ci<=cei; ci++) {
        int i = (ci - pmb->cis)*2 + pmb->is;
        Real tarea = sarea_x2_[0][0](i) + sarea_x2_[0][0](i+1);
        coarse(pmb->cks,cj,ci) =
            (fine(k,j,i)*sarea_x2_[0][0](i) + fine(k,j,i+1)*sarea_x2_[0][0](i+1))/tarea;
      }
    }
  } else { // 1D
    int k = pmb->ks, j = pmb->js;
    pco->Face2Area(k, j, si, ei, sarea_x2_[0][0]);
    for (int ci=csi; ci<=cei; ci++) {
      int i = (ci - pmb->cis)*2 + pmb->is;
      Real tarea = sarea_x2_[0][0](i) + sarea_x2_[0][0](i+1);
      coarse(pmb->cks,pmb->cjs,ci) =
          (fine(k,j,i)*sarea_x2_[0][0](i) + fine(k,j,i+1)*sarea_x2_[0][0](i+1))/tarea;
    }
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::RestrictFieldX3(const AthenaArray<Real> &fine
//!     AthenaArray<Real> &coarse, int csi, int cei, int csj, int cej, int csk, int cek)
//! \brief restrict the x3 field data and set them into the coarse buffer

void MeshRefinement::RestrictFieldX3(
    const AthenaArray<Real> &fine, AthenaArray<Real> &coarse,
    int csi, int cei, int csj, int cej, int csk, int cek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  int si = (csi - pmb->cis)*2 + pmb->is, ei = (cei - pmb->cis)*2 + pmb->is + 1;

  // store the restricted data in the prolongation buffer for later use
  if (pmb->block_size.nx3>1) { // 3D
    for (int ck=csk; ck<=cek; ck++) {
      int k = (ck - pmb->cks)*2 + pmb->ks;
      for (int cj=csj; cj<=cej; cj++) {
        int j = (cj - pmb->cjs)*2 + pmb->js;
        pco->Face3Area(k,   j,  si, ei, sarea_x3_[0][0]);
        pco->Face3Area(k, j+1,  si, ei, sarea_x3_[0][1]);
        for (int ci=csi; ci<=cei; ci++) {
          int i = (ci - pmb->cis)*2 + pmb->is;
          Real tarea = sarea_x3_[0][0](i) + sarea_x3_[0][0](i+1) +
                       sarea_x3_[0][1](i) + sarea_x3_[0][1](i+1);
          coarse(ck,cj,ci)  =
              (fine(k,j  ,i)*sarea_x3_[0][0](i) + fine(k,j  ,i+1)*sarea_x3_[0][0](i+1)
               + fine(k,j+1,i)*sarea_x3_[0][1](i) + fine(k,j+1,i+1)*sarea_x3_[0][1](i+1)
               ) /tarea;
        }
      }
    }
  } else if (pmb->block_size.nx2>1) { // 2D
    int k = pmb->ks;
    for (int cj=csj; cj<=cej; cj++) {
      int j = (cj - pmb->cjs)*2 + pmb->js;
      pco->Face3Area(k,   j, si, ei, sarea_x3_[0][0]);
      pco->Face3Area(k, j+1, si, ei, sarea_x3_[0][1]);
      for (int ci=csi; ci<=cei; ci++) {
        int i = (ci - pmb->cis)*2 + pmb->is;
        Real tarea = sarea_x3_[0][0](i) + sarea_x3_[0][0](i+1) +
                     sarea_x3_[0][1](i) + sarea_x3_[0][1](i+1);
        coarse(pmb->cks,cj,ci) =
            (fine(k,j  ,i)*sarea_x3_[0][0](i) + fine(k,j  ,i+1)*sarea_x3_[0][0](i+1)
             + fine(k,j+1,i)*sarea_x3_[0][1](i) + fine(k,j+1,i+1)*sarea_x3_[0][1](i+1)
             ) /tarea;
      }
    }
  } else { // 1D
    int k = pmb->ks, j = pmb->js;
    pco->Face3Area(k, j, si, ei, sarea_x3_[0][0]);
    for (int ci=csi; ci<=cei; ci++) {
      int i = (ci - pmb->cis)*2 + pmb->is;
      Real tarea = sarea_x3_[0][0](i) + sarea_x3_[0][0](i+1);
      coarse(pmb->cks,pmb->cjs,ci) =
          (fine(k,j,i)*sarea_x3_[0][0](i) + fine(k,j,i+1)*sarea_x3_[0][0](i+1))/tarea;
    }
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::ProlongateCellCenteredValues(
//!       const AthenaArray<Real> &coarse,AthenaArray<Real> &fine, int sn, int en,
//!       int si, int ei, int sj, int ej, int sk, int ek)
//! \brief Prolongate cell centered values

void MeshRefinement::ProlongateCellCenteredValues(
    const AthenaArray<Real> &coarse, AthenaArray<Real> &fine,
    int sn, int en, int si, int ei, int sj, int ej, int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  if (pmb->block_size.nx3 > 1) {
    for (int n=sn; n<=en; n++) {
      for (int k=sk; k<=ek; k++) {
        int fk = (k - pmb->cks)*2 + pmb->ks;
        const Real& x3m = pcoarsec->x3v(k-1);
        const Real& x3c = pcoarsec->x3v(k);
        const Real& x3p = pcoarsec->x3v(k+1);
        Real dx3m = x3c - x3m;
        Real dx3p = x3p - x3c;
        const Real& fx3m = pco->x3v(fk);
        const Real& fx3p = pco->x3v(fk+1);
        Real dx3fm =  x3c - fx3m;
        Real dx3fp =  fx3p - x3c;
        for (int j = sj; j<=ej; j++) {
          int fj = (j - pmb->cjs)*2 + pmb->js;
          const Real& x2m = pcoarsec->x2v(j-1);
          const Real& x2c = pcoarsec->x2v(j);
          const Real& x2p = pcoarsec->x2v(j+1);
          Real dx2m = x2c - x2m;
          Real dx2p = x2p - x2c;
          const Real& fx2m = pco->x2v(fj);
          const Real& fx2p = pco->x2v(fj+1);
          Real dx2fm = x2c - fx2m;
          Real dx2fp = fx2p - x2c;
          for (int i=si; i<=ei; i++) {
            int fi = (i - pmb->cis)*2 + pmb->is;
            const Real& x1m = pcoarsec->x1v(i-1);
            const Real& x1c = pcoarsec->x1v(i);
            const Real& x1p = pcoarsec->x1v(i+1);
            Real dx1m = x1c - x1m;
            Real dx1p = x1p - x1c;
            const Real& fx1m = pco->x1v(fi);
            const Real& fx1p = pco->x1v(fi+1);
            Real dx1fm = x1c - fx1m;
            Real dx1fp = fx1p - x1c;
            Real ccval = coarse(n,k,j,i);

            // calculate 3D gradients using the minmod limiter
            Real gx1m = (ccval - coarse(n,k,j,i-1))/dx1m;
            Real gx1p = (coarse(n,k,j,i+1) - ccval)/dx1p;
            Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*
                        std::min(std::abs(gx1m), std::abs(gx1p));
            Real gx2m = (ccval - coarse(n,k,j-1,i))/dx2m;
            Real gx2p = (coarse(n,k,j+1,i) - ccval)/dx2p;
            Real gx2c = 0.5*(SIGN(gx2m) + SIGN(gx2p))*
                        std::min(std::abs(gx2m), std::abs(gx2p));
            Real gx3m = (ccval - coarse(n,k-1,j,i))/dx3m;
            Real gx3p = (coarse(n,k+1,j,i) - ccval)/dx3p;
            Real gx3c = 0.5*(SIGN(gx3m) + SIGN(gx3p))*
                        std::min(std::abs(gx3m), std::abs(gx3p));

            // KGF: add the off-centered quantities first to preserve FP symmetry
            // interpolate onto the finer grid
            fine(n,fk  ,fj  ,fi  ) = ccval - (gx1c*dx1fm + gx2c*dx2fm + gx3c*dx3fm);
            fine(n,fk  ,fj  ,fi+1) = ccval + (gx1c*dx1fp - gx2c*dx2fm - gx3c*dx3fm);
            fine(n,fk  ,fj+1,fi  ) = ccval - (gx1c*dx1fm - gx2c*dx2fp + gx3c*dx3fm);
            fine(n,fk  ,fj+1,fi+1) = ccval + (gx1c*dx1fp + gx2c*dx2fp - gx3c*dx3fm);
            fine(n,fk+1,fj  ,fi  ) = ccval - (gx1c*dx1fm + gx2c*dx2fm - gx3c*dx3fp);
            fine(n,fk+1,fj  ,fi+1) = ccval + (gx1c*dx1fp - gx2c*dx2fm + gx3c*dx3fp);
            fine(n,fk+1,fj+1,fi  ) = ccval - (gx1c*dx1fm - gx2c*dx2fp - gx3c*dx3fp);
            fine(n,fk+1,fj+1,fi+1) = ccval + (gx1c*dx1fp + gx2c*dx2fp + gx3c*dx3fp);
          }
        }
      }
    }
  } else if (pmb->block_size.nx2 > 1) {
    int k = pmb->cks, fk = pmb->ks;
    for (int n=sn; n<=en; n++) {
      for (int j=sj; j<=ej; j++) {
        int fj = (j - pmb->cjs)*2 + pmb->js;
        const Real& x2m = pcoarsec->x2v(j-1);
        const Real& x2c = pcoarsec->x2v(j);
        const Real& x2p = pcoarsec->x2v(j+1);
        Real dx2m = x2c - x2m;
        Real dx2p = x2p - x2c;
        const Real& fx2m = pco->x2v(fj);
        const Real& fx2p = pco->x2v(fj+1);
        Real dx2fm = x2c - fx2m;
        Real dx2fp = fx2p - x2c;
        for (int i=si; i<=ei; i++) {
          int fi = (i - pmb->cis)*2 + pmb->is;
          const Real& x1m = pcoarsec->x1v(i-1);
          const Real& x1c = pcoarsec->x1v(i);
          const Real& x1p = pcoarsec->x1v(i+1);
          Real dx1m = x1c - x1m;
          Real dx1p = x1p - x1c;
          const Real& fx1m = pco->x1v(fi);
          const Real& fx1p = pco->x1v(fi+1);
          Real dx1fm = x1c - fx1m;
          Real dx1fp = fx1p - x1c;
          Real ccval = coarse(n,k,j,i);

          // calculate 2D gradients using the minmod limiter
          Real gx1m = (ccval - coarse(n,k,j,i-1))/dx1m;
          Real gx1p = (coarse(n,k,j,i+1) - ccval)/dx1p;
          Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*
                      std::min(std::abs(gx1m), std::abs(gx1p));
          Real gx2m = (ccval - coarse(n,k,j-1,i))/dx2m;
          Real gx2p = (coarse(n,k,j+1,i) - ccval)/dx2p;
          Real gx2c = 0.5*(SIGN(gx2m) + SIGN(gx2p))*
                      std::min(std::abs(gx2m), std::abs(gx2p));

          // KGF: add the off-centered quantities first to preserve FP symmetry
          // interpolate onto the finer grid
          fine(n,fk  ,fj  ,fi  ) = ccval - (gx1c*dx1fm + gx2c*dx2fm);
          fine(n,fk  ,fj  ,fi+1) = ccval + (gx1c*dx1fp - gx2c*dx2fm);
          fine(n,fk  ,fj+1,fi  ) = ccval - (gx1c*dx1fm - gx2c*dx2fp);
          fine(n,fk  ,fj+1,fi+1) = ccval + (gx1c*dx1fp + gx2c*dx2fp);
        }
      }
    }
  } else { // 1D
    int k = pmb->cks, fk = pmb->ks, j = pmb->cjs, fj = pmb->js;
    for (int n=sn; n<=en; n++) {
      for (int i=si; i<=ei; i++) {
        int fi = (i - pmb->cis)*2 + pmb->is;
        const Real& x1m = pcoarsec->x1v(i-1);
        const Real& x1c = pcoarsec->x1v(i);
        const Real& x1p = pcoarsec->x1v(i+1);
        Real dx1m = x1c - x1m;
        Real dx1p = x1p - x1c;
        const Real& fx1m = pco->x1v(fi);
        const Real& fx1p = pco->x1v(fi+1);
        Real dx1fm = x1c - fx1m;
        Real dx1fp = fx1p - x1c;
        Real ccval = coarse(n,k,j,i);

        // calculate 1D gradient using the min-mod limiter
        Real gx1m = (ccval - coarse(n,k,j,i-1))/dx1m;
        Real gx1p = (coarse(n,k,j,i+1) - ccval)/dx1p;
        Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*std::min(std::abs(gx1m),
                                                           std::abs(gx1p));

        // interpolate on to the finer grid
        fine(n,fk  ,fj  ,fi  ) = ccval - gx1c*dx1fm;
        fine(n,fk  ,fj  ,fi+1) = ccval + gx1c*dx1fp;
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \brief Piecewise-constant cell-centred prolongation for linear correction vectors.

void MeshRefinement::ProlongateCellCenteredValuesConstant(
    const AthenaArray<Real> &coarse, AthenaArray<Real> &fine,
    int sn, int en, int si, int ei, int sj, int ej, int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  const int nk = pmb->block_size.nx3 > 1 ? 2 : 1;
  const int nj = pmb->block_size.nx2 > 1 ? 2 : 1;
  for (int n = sn; n <= en; ++n) {
    for (int k = sk; k <= ek; ++k) {
      const int fk = (k - pmb->cks)*2 + pmb->ks;
      for (int j = sj; j <= ej; ++j) {
        const int fj = (j - pmb->cjs)*2 + pmb->js;
        for (int i = si; i <= ei; ++i) {
          const int fi = (i - pmb->cis)*2 + pmb->is;
          const Real value = coarse(n,k,j,i);
          for (int ok = 0; ok < nk; ++ok)
            for (int oj = 0; oj < nj; ++oj)
              for (int oi = 0; oi < 2; ++oi)
                fine(n,fk+ok,fj+oj,fi+oi) = value;
        }
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \brief Tangent of minmod-limited cell-centred prolongation about a base state.

void MeshRefinement::ProlongateCellCenteredValuesMinmodTangent(
    const AthenaArray<Real> &base_coarse,
    const AthenaArray<Real> &coarse_delta, AthenaArray<Real> &fine_delta,
    int sn, int en, int si, int ei, int sj, int ej, int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  const bool has_x2 = pmb->block_size.nx2 > 1;
  const bool has_x3 = pmb->block_size.nx3 > 1;
  const int nj = has_x2 ? 2 : 1;
  const int nk = has_x3 ? 2 : 1;

  for (int n = sn; n <= en; ++n) {
    for (int k = sk; k <= ek; ++k) {
      const int fk = (k - pmb->cks)*2 + pmb->ks;
      for (int j = sj; j <= ej; ++j) {
        const int fj = (j - pmb->cjs)*2 + pmb->js;
        for (int i = si; i <= ei; ++i) {
          const int fi = (i - pmb->cis)*2 + pmb->is;
          const Real bc = base_coarse(n,k,j,i);
          const Real dc = coarse_delta(n,k,j,i);

          const Real dx1m = pcoarsec->x1v(i) - pcoarsec->x1v(i-1);
          const Real dx1p = pcoarsec->x1v(i+1) - pcoarsec->x1v(i);
          const Real b1m = (bc - base_coarse(n,k,j,i-1))/dx1m;
          const Real b1p = (base_coarse(n,k,j,i+1) - bc)/dx1p;
          const Real d1m = (dc - coarse_delta(n,k,j,i-1))/dx1m;
          const Real d1p = (coarse_delta(n,k,j,i+1) - dc)/dx1p;
          const Real g1 = MinmodTangent(b1m, b1p, d1m, d1p);

          Real g2 = 0.0;
          if (has_x2) {
            const Real dx2m = pcoarsec->x2v(j) - pcoarsec->x2v(j-1);
            const Real dx2p = pcoarsec->x2v(j+1) - pcoarsec->x2v(j);
            const Real b2m = (bc - base_coarse(n,k,j-1,i))/dx2m;
            const Real b2p = (base_coarse(n,k,j+1,i) - bc)/dx2p;
            const Real d2m = (dc - coarse_delta(n,k,j-1,i))/dx2m;
            const Real d2p = (coarse_delta(n,k,j+1,i) - dc)/dx2p;
            g2 = MinmodTangent(b2m, b2p, d2m, d2p);
          }

          Real g3 = 0.0;
          if (has_x3) {
            const Real dx3m = pcoarsec->x3v(k) - pcoarsec->x3v(k-1);
            const Real dx3p = pcoarsec->x3v(k+1) - pcoarsec->x3v(k);
            const Real b3m = (bc - base_coarse(n,k-1,j,i))/dx3m;
            const Real b3p = (base_coarse(n,k+1,j,i) - bc)/dx3p;
            const Real d3m = (dc - coarse_delta(n,k-1,j,i))/dx3m;
            const Real d3p = (coarse_delta(n,k+1,j,i) - dc)/dx3p;
            g3 = MinmodTangent(b3m, b3p, d3m, d3p);
          }

          for (int ok = 0; ok < nk; ++ok) {
            const Real dz = has_x3 ? pco->x3v(fk+ok) - pcoarsec->x3v(k) : 0.0;
            for (int oj = 0; oj < nj; ++oj) {
              const Real dy = has_x2 ? pco->x2v(fj+oj) - pcoarsec->x2v(j) : 0.0;
              for (int oi = 0; oi < 2; ++oi) {
                const Real dx = pco->x1v(fi+oi) - pcoarsec->x1v(i);
                fine_delta(n,fk+ok,fj+oj,fi+oi) = dc + g1*dx + g2*dy + g3*dz;
              }
            }
          }
        }
      }
    }
  }
}



//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::ProlongateCellCenteredValues(
//        const AthenaArray<Real> &coarse,AthenaArray<Real> &fine,
//      int array_order, int sn, int en,,
//        int si, int ei, int sj, int ej, int sk, int ek)
//  \brief Prolongate cell centered values for radiation variables

void MeshRefinement::ProlongateCellCenteredValues(
    const AthenaArray<Real> &coarse, AthenaArray<Real> &fine,
    int array_order,
    int sn, int en, int si, int ei, int sj, int ej, int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;

  if (array_order < 0) {
    if (pmb->block_size.nx3 > 1) {
      for (int k=sk; k<=ek; k++) {
        int fk = (k - pmb->cks)*2 + pmb->ks;
        const Real& x3m = pcoarsec->x3v(k-1);
        const Real& x3c = pcoarsec->x3v(k);
        const Real& x3p = pcoarsec->x3v(k+1);
        Real dx3m = x3c - x3m;
        Real dx3p = x3p - x3c;
        const Real& fx3m = pco->x3v(fk);
        const Real& fx3p = pco->x3v(fk+1);
        Real dx3fm =  x3c - fx3m;
        Real dx3fp =  fx3p - x3c;
        for (int j = sj; j<=ej; j++) {
          int fj = (j - pmb->cjs)*2 + pmb->js;
          const Real& x2m = pcoarsec->x2v(j-1);
          const Real& x2c = pcoarsec->x2v(j);
          const Real& x2p = pcoarsec->x2v(j+1);
          Real dx2m = x2c - x2m;
          Real dx2p = x2p - x2c;
          const Real& fx2m = pco->x2v(fj);
          const Real& fx2p = pco->x2v(fj+1);
          Real dx2fm = x2c - fx2m;
          Real dx2fp = fx2p - x2c;
          for (int i=si; i<=ei; i++) {
            int fi = (i - pmb->cis)*2 + pmb->is;
            const Real& x1m = pcoarsec->x1v(i-1);
            const Real& x1c = pcoarsec->x1v(i);
            const Real& x1p = pcoarsec->x1v(i+1);
            Real dx1m = x1c - x1m;
            Real dx1p = x1p - x1c;
            const Real& fx1m = pco->x1v(fi);
            const Real& fx1p = pco->x1v(fi+1);
            Real dx1fm = x1c - fx1m;
            Real dx1fp = fx1p - x1c;

            for (int n=sn; n<=en; n++) {
              Real ccval = coarse(k,j,i,n);
              // calculate 3D gradients using the minmod limiter
              Real gx1m = (ccval - coarse(k,j,i-1,n))/dx1m;
              Real gx1p = (coarse(k,j,i+1,n) - ccval)/dx1p;
              Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*
                          std::min(std::abs(gx1m), std::abs(gx1p));
              Real gx2m = (ccval - coarse(k,j-1,i,n))/dx2m;
              Real gx2p = (coarse(k,j+1,i,n) - ccval)/dx2p;
              Real gx2c = 0.5*(SIGN(gx2m) + SIGN(gx2p))*
                          std::min(std::abs(gx2m), std::abs(gx2p));
              Real gx3m = (ccval - coarse(k-1,j,i,n))/dx3m;
              Real gx3p = (coarse(k+1,j,i,n) - ccval)/dx3p;
              Real gx3c = 0.5*(SIGN(gx3m) + SIGN(gx3p))*
                          std::min(std::abs(gx3m), std::abs(gx3p));

              // KGF: add the off-centered quantities first to preserve FP symmetry
              // interpolate onto the finer grid
              fine(fk  ,fj  ,fi  ,n) = ccval - (gx1c*dx1fm + gx2c*dx2fm + gx3c*dx3fm);
              fine(fk  ,fj  ,fi+1,n) = ccval + (gx1c*dx1fp - gx2c*dx2fm - gx3c*dx3fm);
              fine(fk  ,fj+1,fi  ,n) = ccval - (gx1c*dx1fm - gx2c*dx2fp + gx3c*dx3fm);
              fine(fk  ,fj+1,fi+1,n) = ccval + (gx1c*dx1fp + gx2c*dx2fp - gx3c*dx3fm);
              fine(fk+1,fj  ,fi  ,n) = ccval - (gx1c*dx1fm + gx2c*dx2fm - gx3c*dx3fp);
              fine(fk+1,fj  ,fi+1,n) = ccval + (gx1c*dx1fp - gx2c*dx2fm + gx3c*dx3fp);
              fine(fk+1,fj+1,fi  ,n) = ccval - (gx1c*dx1fm - gx2c*dx2fp - gx3c*dx3fp);
              fine(fk+1,fj+1,fi+1,n) = ccval + (gx1c*dx1fp + gx2c*dx2fp + gx3c*dx3fp);
            }
          }
        }
      }
    } else if (pmb->block_size.nx2 > 1) {
      int k = pmb->cks, fk = pmb->ks;
      for (int j=sj; j<=ej; j++) {
        int fj = (j - pmb->cjs)*2 + pmb->js;
        const Real& x2m = pcoarsec->x2v(j-1);
        const Real& x2c = pcoarsec->x2v(j);
        const Real& x2p = pcoarsec->x2v(j+1);
        Real dx2m = x2c - x2m;
        Real dx2p = x2p - x2c;
        const Real& fx2m = pco->x2v(fj);
        const Real& fx2p = pco->x2v(fj+1);
        Real dx2fm = x2c - fx2m;
        Real dx2fp = fx2p - x2c;
        for (int i=si; i<=ei; i++) {
          int fi = (i - pmb->cis)*2 + pmb->is;
          const Real& x1m = pcoarsec->x1v(i-1);
          const Real& x1c = pcoarsec->x1v(i);
          const Real& x1p = pcoarsec->x1v(i+1);
          Real dx1m = x1c - x1m;
          Real dx1p = x1p - x1c;
          const Real& fx1m = pco->x1v(fi);
          const Real& fx1p = pco->x1v(fi+1);
          Real dx1fm = x1c - fx1m;
          Real dx1fp = fx1p - x1c;
          for (int n=sn; n<=en; n++) {
            Real ccval = coarse(k,j,i,n);

            // calculate 2D gradients using the minmod limiter
            Real gx1m = (ccval - coarse(k,j,i-1,n))/dx1m;
            Real gx1p = (coarse(k,j,i+1,n) - ccval)/dx1p;
            Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*
                        std::min(std::abs(gx1m), std::abs(gx1p));
            Real gx2m = (ccval - coarse(k,j-1,i,n))/dx2m;
            Real gx2p = (coarse(k,j+1,i,n) - ccval)/dx2p;
            Real gx2c = 0.5*(SIGN(gx2m) + SIGN(gx2p))*
                        std::min(std::abs(gx2m), std::abs(gx2p));

            // KGF: add the off-centered quantities first to preserve FP symmetry
            // interpolate onto the finer grid
            fine(fk  ,fj  ,fi  ,n) = ccval - (gx1c*dx1fm + gx2c*dx2fm);
            fine(fk  ,fj  ,fi+1,n) = ccval + (gx1c*dx1fp - gx2c*dx2fm);
            fine(fk  ,fj+1,fi  ,n) = ccval - (gx1c*dx1fm - gx2c*dx2fp);
            fine(fk  ,fj+1,fi+1,n) = ccval + (gx1c*dx1fp + gx2c*dx2fp);
          }
        }
      }
    } else { // 1D
      int k = pmb->cks, fk = pmb->ks, j = pmb->cjs, fj = pmb->js;

      for (int i=si; i<=ei; i++) {
        int fi = (i - pmb->cis)*2 + pmb->is;
        const Real& x1m = pcoarsec->x1v(i-1);
        const Real& x1c = pcoarsec->x1v(i);
        const Real& x1p = pcoarsec->x1v(i+1);
        Real dx1m = x1c - x1m;
        Real dx1p = x1p - x1c;
        const Real& fx1m = pco->x1v(fi);
        const Real& fx1p = pco->x1v(fi+1);
        Real dx1fm = x1c - fx1m;
        Real dx1fp = fx1p - x1c;
        for (int n=sn; n<=en; n++) {
          Real ccval = coarse(k,j,i,n);
          // calculate 1D gradient using the min-mod limiter
          Real gx1m = (ccval - coarse(k,j,i-1,n))/dx1m;
          Real gx1p = (coarse(k,j,i+1,n) - ccval)/dx1p;
          Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*std::min(std::abs(gx1m),
                                                             std::abs(gx1p));
          // interpolate on to the finer grid
          fine(fk  ,fj  ,fi  ,n) = ccval - gx1c*dx1fm;
          fine(fk  ,fj  ,fi+1,n) = ccval + gx1c*dx1fp;
        }
      }
    }
  }
  return;
}


//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::ProlongateSharedFieldX1(const AthenaArray<Real> &coarse,
//!     AthenaArray<Real> &fine, int si, int ei, int sj, int ej, int sk, int ek)
//! \brief prolongate x1 face-centered fields shared between coarse and fine levels

void MeshRefinement::ProlongateSharedFieldX1(
    const AthenaArray<Real> &coarse, AthenaArray<Real> &fine,
    int si, int ei, int sj, int ej, int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  int fsi = (si - pmb->cis)*2 + pmb->is, fei = (ei - pmb->cis)*2 + pmb->is + 1;
  if (pmb->block_size.nx3 > 1) {
    if (fluxinterp_) {
      for (int k=sk; k<=ek; k++) {
        int fk = (k - pmb->cks)*2 + pmb->ks;
        const Real& x3m = pcoarsec->x3s1(k-1);
        const Real& x3c = pcoarsec->x3s1(k);
        const Real& x3p = pcoarsec->x3s1(k+1);
        Real dx3m = x3c - x3m;
        Real dx3p = x3p - x3c;
        const Real& fx3m = pco->x3s1(fk);
        const Real& fx3p = pco->x3s1(fk+1);
        Real dfx3 = fx3p - fx3m;
        for (int j=sj; j<=ej; j++) {
          int fj = (j - pmb->cjs)*2 + pmb->js;
          const Real& x2m = pcoarsec->x2s1(j-1);
          const Real& x2c = pcoarsec->x2s1(j);
          const Real& x2p = pcoarsec->x2s1(j+1);
          Real dx2m = x2c - x2m;
          Real dx2p = x2p - x2c;
          const Real& fx2m = pco->x2s1(fj);
          const Real& fx2p = pco->x2s1(fj+1);
          Real dfx2 = fx2p - fx2m;
          pco->Face1Area(fk,   fj,   fsi, fei, sarea_x1_[0][0]);
          pco->Face1Area(fk,   fj+1, fsi, fei, sarea_x1_[0][1]);
          pco->Face1Area(fk+1, fj,   fsi, fei, sarea_x1_[1][0]);
          pco->Face1Area(fk+1, fj+1, fsi, fei, sarea_x1_[1][1]);
          pcoarsec->Face1Area(k, j, si, ei, csarea_x1_);
          for (int i=si; i<=ei; i++) {
            int fi = (i - pmb->cis)*2 + pmb->is;
            Real ccval = coarse(k,j,i);
            Real csarea = csarea_x1_(i);
            Real fsa00 = sarea_x1_[0][0](fi);
            Real fsa01 = sarea_x1_[0][1](fi);
            Real fsa10 = sarea_x1_[1][0](fi);
            Real fsa11 = sarea_x1_[1][1](fi);

            Real gx2m = (ccval - coarse(k,j-1,i))/dx2m;
            Real gx2p = (coarse(k,j+1,i) - ccval)/dx2p;
            Real gx2c = 0.5*(SIGN(gx2m) + SIGN(gx2p))*std::min(std::abs(gx2m),
                                                               std::abs(gx2p));
            Real gx3m = (ccval - coarse(k-1,j,i))/dx3m;
            Real gx3p = (coarse(k+1,j,i) - ccval)/dx3p;
            Real gx3c = 0.5*(SIGN(gx3m) + SIGN(gx3p))*std::min(std::abs(gx3m),
                                                               std::abs(gx3p));
            fine(fk  ,fj  ,fi) = ccval - gx2c*dfx2*(fsa01 + fsa11)/csarea
                                       - gx3c*dfx3*(fsa10 + fsa11)/csarea;
            fine(fk  ,fj+1,fi) = ccval + gx2c*dfx2*(fsa00 + fsa10)/csarea
                                       - gx3c*dfx3*(fsa10 + fsa11)/csarea;
            fine(fk+1,fj  ,fi) = ccval - gx2c*dfx2*(fsa01 + fsa11)/csarea
                                       + gx3c*dfx3*(fsa00 + fsa01)/csarea;
            fine(fk+1,fj+1,fi) = ccval + gx2c*dfx2*(fsa00 + fsa10)/csarea
                                       + gx3c*dfx3*(fsa00 + fsa01)/csarea;
          }
        }
      }
    } else {
      for (int k=sk; k<=ek; k++) {
        int fk = (k - pmb->cks)*2 + pmb->ks;
        const Real& x3m = pcoarsec->x3s1(k-1);
        const Real& x3c = pcoarsec->x3s1(k);
        const Real& x3p = pcoarsec->x3s1(k+1);
        Real dx3m = x3c - x3m;
        Real dx3p = x3p - x3c;
        const Real& fx3m = pco->x3s1(fk);
        const Real& fx3p = pco->x3s1(fk+1);
        for (int j=sj; j<=ej; j++) {
          int fj = (j - pmb->cjs)*2 + pmb->js;
          const Real& x2m = pcoarsec->x2s1(j-1);
          const Real& x2c = pcoarsec->x2s1(j);
          const Real& x2p = pcoarsec->x2s1(j+1);
          Real dx2m = x2c - x2m;
          Real dx2p = x2p - x2c;
          const Real& fx2m = pco->x2s1(fj);
          const Real& fx2p = pco->x2s1(fj+1);
          for (int i=si; i<=ei; i++) {
            int fi = (i - pmb->cis)*2 + pmb->is;
            Real ccval = coarse(k,j,i);

            Real gx2m = (ccval - coarse(k,j-1,i))/dx2m;
            Real gx2p = (coarse(k,j+1,i) - ccval)/dx2p;
            Real gx2c = 0.5*(SIGN(gx2m) + SIGN(gx2p))*std::min(std::abs(gx2m),
                                                             std::abs(gx2p));
            Real gx3m = (ccval - coarse(k-1,j,i))/dx3m;
            Real gx3p = (coarse(k+1,j,i) - ccval)/dx3p;
            Real gx3c = 0.5*(SIGN(gx3m) + SIGN(gx3p))*std::min(std::abs(gx3m),
                                                             std::abs(gx3p));
            fine(fk  ,fj  ,fi) = ccval - gx2c*(x2c - fx2m) - gx3c*(x3c - fx3m);
            fine(fk  ,fj+1,fi) = ccval + gx2c*(fx2p - x2c) - gx3c*(x3c - fx3m);
            fine(fk+1,fj  ,fi) = ccval - gx2c*(x2c - fx2m) + gx3c*(fx3p - x3c);
            fine(fk+1,fj+1,fi) = ccval + gx2c*(fx2p - x2c) + gx3c*(fx3p - x3c);
          }
        }
      }
    }
  } else if (pmb->block_size.nx2 > 1) {
    int k = pmb->cks, fk = pmb->ks;
    for (int j=sj; j<=ej; j++) {
      int fj = (j - pmb->cjs)*2 + pmb->js;
      const Real& x2m = pcoarsec->x2s1(j-1);
      const Real& x2c = pcoarsec->x2s1(j);
      const Real& x2p = pcoarsec->x2s1(j+1);
      Real dx2m = x2c - x2m;
      Real dx2p = x2p - x2c;
      const Real& fx2m = pco->x2s1(fj);
      const Real& fx2p = pco->x2s1(fj+1);
      for (int i=si; i<=ei; i++) {
        int fi = (i - pmb->cis)*2 + pmb->is;
        Real ccval = coarse(k,j,i);

        Real gx2m = (ccval - coarse(k,j-1,i))/dx2m;
        Real gx2p = (coarse(k,j+1,i) - ccval)/dx2p;
        Real gx2c = 0.5*(SIGN(gx2m) + SIGN(gx2p))*std::min(std::abs(gx2m),
                                                           std::abs(gx2p));

        fine(fk,fj  ,fi) = ccval - gx2c*(x2c - fx2m);
        fine(fk,fj+1,fi) = ccval + gx2c*(fx2p - x2c);
      }
    }
  } else { // 1D
    for (int i=si; i<=ei; i++) {
      int fi = (i - pmb->cis)*2 + pmb->is;
      fine(0,0,fi) = coarse(0,0,i);
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::ProlongateSharedFieldX2(const AthenaArray<Real> &coarse,
//!     AthenaArray<Real> &fine, int si, int ei, int sj, int ej, int sk, int ek)
//! \brief prolongate x2 face-centered fields shared between coarse and fine levels

void MeshRefinement::ProlongateSharedFieldX2(
    const AthenaArray<Real> &coarse, AthenaArray<Real> &fine,
    int si, int ei, int sj, int ej, int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  int fsi = (si - pmb->cis)*2 + pmb->is, fei = (ei - pmb->cis)*2 + pmb->is + 1;
  if (pmb->block_size.nx3 > 1) {
    if (fluxinterp_) {
      for (int k=sk; k<=ek; k++) {
        int fk = (k - pmb->cks)*2 + pmb->ks;
        const Real& x3m = pcoarsec->x3s2(k-1);
        const Real& x3c = pcoarsec->x3s2(k);
        const Real& x3p = pcoarsec->x3s2(k+1);
        Real dx3m = x3c - x3m;
        Real dx3p = x3p - x3c;
        const Real& fx3m = pco->x3s2(fk);
        const Real& fx3p = pco->x3s2(fk+1);
        Real dfx3 = fx3p - fx3m;
        for (int j=sj; j<=ej; j++) {
          int fj = (j - pmb->cjs)*2 + pmb->js;
          pco->Face2Area(fk,   fj,  fsi, fei, sarea_x2_[0][0]);
          pco->Face2Area(fk+1, fj,  fsi, fei, sarea_x2_[1][0]);
          pcoarsec->Face2Area(k, j, si, ei, csarea_x2_);
          for (int i=si; i<=ei; i++) {
            int fi = (i - pmb->cis)*2 + pmb->is;
            const Real& x1m = pcoarsec->x1s2(i-1);
            const Real& x1c = pcoarsec->x1s2(i);
            const Real& x1p = pcoarsec->x1s2(i+1);
            Real dx1m = x1c - x1m;
            Real dx1p = x1p - x1c;
            const Real& fx1m = pco->x1s2(fi);
            const Real& fx1p = pco->x1s2(fi+1);
            Real ccval = coarse(k,j,i);
            Real dfx1 = fx1p - fx1m;
            Real csarea = csarea_x2_(i) + TINY_NUMBER;
            Real fsa00 = sarea_x2_[0][0](fi);
            Real fsa01 = sarea_x2_[0][0](fi+1);
            Real fsa10 = sarea_x2_[1][0](fi);
            Real fsa11 = sarea_x2_[1][0](fi+1);

            Real gx1m = (ccval - coarse(k,j,i-1))/dx1m;
            Real gx1p = (coarse(k,j,i+1) - ccval)/dx1p;
            Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*std::min(std::abs(gx1m),
                                                             std::abs(gx1p));
            Real gx3m = (ccval - coarse(k-1,j,i))/dx3m;
            Real gx3p = (coarse(k+1,j,i) - ccval)/dx3p;
            Real gx3c = 0.5*(SIGN(gx3m) + SIGN(gx3p))*std::min(std::abs(gx3m),
                                                             std::abs(gx3p));

            fine(fk  ,fj  ,fi) = ccval - gx1c*dfx1*(fsa01 + fsa11)/csarea
                                       - gx3c*dfx3*(fsa10 + fsa11)/csarea;
            fine(fk  ,fj,fi+1) = ccval + gx1c*dfx1*(fsa00 + fsa10)/csarea
                                       - gx3c*dfx3*(fsa10 + fsa11)/csarea;
            fine(fk+1,fj  ,fi) = ccval - gx1c*dfx1*(fsa01 + fsa11)/csarea
                                       + gx3c*dfx3*(fsa00 + fsa01)/csarea;
            fine(fk+1,fj,fi+1) = ccval + gx1c*dfx1*(fsa00 + fsa10)/csarea
                                       + gx3c*dfx3*(fsa00 + fsa01)/csarea;
          }
        }
      }
    } else {
      for (int k=sk; k<=ek; k++) {
        int fk = (k - pmb->cks)*2 + pmb->ks;
        const Real& x3m = pcoarsec->x3s2(k-1);
        const Real& x3c = pcoarsec->x3s2(k);
        const Real& x3p = pcoarsec->x3s2(k+1);
        Real dx3m = x3c - x3m;
        Real dx3p = x3p - x3c;
        const Real& fx3m = pco->x3s2(fk);
        const Real& fx3p = pco->x3s2(fk+1);
        for (int j=sj; j<=ej; j++) {
          int fj = (j - pmb->cjs)*2 + pmb->js;
          for (int i=si; i<=ei; i++) {
            int fi = (i - pmb->cis)*2 + pmb->is;
            const Real& x1m = pcoarsec->x1s2(i-1);
            const Real& x1c = pcoarsec->x1s2(i);
            const Real& x1p = pcoarsec->x1s2(i+1);
            Real dx1m = x1c - x1m;
            Real dx1p = x1p - x1c;
            const Real& fx1m = pco->x1s2(fi);
            const Real& fx1p = pco->x1s2(fi+1);
            Real ccval = coarse(k,j,i);

            Real gx1m = (ccval - coarse(k,j,i-1))/dx1m;
            Real gx1p = (coarse(k,j,i+1) - ccval)/dx1p;
            Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*std::min(std::abs(gx1m),
                                                               std::abs(gx1p));
            Real gx3m = (ccval - coarse(k-1,j,i))/dx3m;
            Real gx3p = (coarse(k+1,j,i) - ccval)/dx3p;
            Real gx3c = 0.5*(SIGN(gx3m) + SIGN(gx3p))*std::min(std::abs(gx3m),
                                                               std::abs(gx3p));
            fine(fk  ,fj,fi  ) = ccval - gx1c*(x1c - fx1m) - gx3c*(x3c - fx3m);
            fine(fk  ,fj,fi+1) = ccval + gx1c*(fx1p - x1c) - gx3c*(x3c - fx3m);
            fine(fk+1,fj,fi  ) = ccval - gx1c*(x1c - fx1m) + gx3c*(fx3p - x3c);
            fine(fk+1,fj,fi+1) = ccval + gx1c*(fx1p - x1c) + gx3c*(fx3p - x3c);
          }
        }
      }
    }
  } else if (pmb->block_size.nx2 > 1) {
    int k = pmb->cks, fk = pmb->ks;
    for (int j=sj; j<=ej; j++) {
      int fj = (j - pmb->cjs)*2 + pmb->js;
      for (int i=si; i<=ei; i++) {
        int fi = (i - pmb->cis)*2 + pmb->is;
        const Real& x1m = pcoarsec->x1s2(i-1);
        const Real& x1c = pcoarsec->x1s2(i);
        const Real& x1p = pcoarsec->x1s2(i+1);
        const Real& fx1m = pco->x1s2(fi);
        const Real& fx1p = pco->x1s2(fi+1);
        Real ccval = coarse(k,j,i);

        Real gx1m = (ccval - coarse(k,j,i-1))/(x1c - x1m);
        Real gx1p = (coarse(k,j,i+1) - ccval)/(x1p - x1c);
        Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*std::min(std::abs(gx1m),
                                                           std::abs(gx1p));

        fine(fk,fj,fi  ) = ccval - gx1c*(x1c - fx1m);
        fine(fk,fj,fi+1) = ccval + gx1c*(fx1p - x1c);
      }
    }
  } else {
    for (int i=si; i<=ei; i++) {
      int fi = (i - pmb->cis)*2 + pmb->is;
      Real gxm = (coarse(0,0,i) - coarse(0,0,i-1))
                 /(pcoarsec->x1s2(i) - pcoarsec->x1s2(i-1));
      Real gxp = (coarse(0,0,i+1) - coarse(0,0,i))
                 /(pcoarsec->x1s2(i+1) - pcoarsec->x1s2(i));
      Real gxc = 0.5*(SIGN(gxm) + SIGN(gxp))*std::min(std::abs(gxm),
                                                      std::abs(gxp));
      fine(0,0,fi  ) = fine(0,1,fi  )
                     = coarse(0,0,i) - gxc*(pcoarsec->x1s2(i) - pco->x1s2(fi));
      fine(0,0,fi+1) = fine(0,1,fi+1)
                     = coarse(0,0,i) + gxc*(pco->x1s2(fi+1) - pcoarsec->x1s2(i));
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::ProlongateSharedFieldX3(const AthenaArray<Real> &coarse,
//!     AthenaArray<Real> &fine, int si, int ei, int sj, int ej, int sk, int ek)
//! \brief prolongate x3 face-centered fields shared between coarse and fine levels

void MeshRefinement::ProlongateSharedFieldX3(
    const AthenaArray<Real> &coarse, AthenaArray<Real> &fine,
    int si, int ei, int sj, int ej, int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  int fsi = (si - pmb->cis)*2 + pmb->is, fei = (ei - pmb->cis)*2 + pmb->is + 1;
  if (pmb->block_size.nx3 > 1) {
    if (fluxinterp_) {
      for (int k=sk; k<=ek; k++) {
        int fk = (k - pmb->cks)*2 + pmb->ks;
        for (int j=sj; j<=ej; j++) {
          int fj = (j - pmb->cjs)*2 + pmb->js;
          const Real& x2m = pcoarsec->x2s3(j-1);
          const Real& x2c = pcoarsec->x2s3(j);
          const Real& x2p = pcoarsec->x2s3(j+1);
          Real dx2m = x2c - x2m;
          Real dx2p = x2p - x2c;
          const Real& fx2m = pco->x2s3(fj);
          const Real& fx2p = pco->x2s3(fj+1);
          Real dfx2 = fx2p - fx2m;
          pco->Face3Area(fk,   fj,  fsi, fei, sarea_x3_[0][0]);
          pco->Face3Area(fk, fj+1,  fsi, fei, sarea_x3_[0][1]);
          pcoarsec->Face3Area(k, j, si, ei, csarea_x3_);

          for (int i=si; i<=ei; i++) {
            int fi = (i - pmb->cis)*2 + pmb->is;
            const Real& x1m = pcoarsec->x1s3(i-1);
            const Real& x1c = pcoarsec->x1s3(i);
            const Real& x1p = pcoarsec->x1s3(i+1);
            Real dx1m = x1c - x1m;
            Real dx1p = x1p - x1c;
            const Real& fx1m = pco->x1s3(fi);
            const Real& fx1p = pco->x1s3(fi+1);
            Real ccval = coarse(k,j,i);

            Real gx1m = (ccval - coarse(k,j,i-1))/dx1m;
            Real gx1p = (coarse(k,j,i+1) - ccval)/dx1p;
            Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*std::min(std::abs(gx1m),
                                                             std::abs(gx1p));
            Real gx2m = (ccval - coarse(k,j-1,i))/dx2m;
            Real gx2p = (coarse(k,j+1,i) - ccval)/dx2p;
            Real gx2c = 0.5*(SIGN(gx2m) + SIGN(gx2p))*std::min(std::abs(gx2m),
                                                             std::abs(gx2p));
            Real dfx1 = fx1p - fx1m;
            Real csarea = csarea_x3_(i);
            Real fsa00 = sarea_x3_[0][0](fi);
            Real fsa01 = sarea_x3_[0][0](fi+1);
            Real fsa10 = sarea_x3_[0][1](fi);
            Real fsa11 = sarea_x3_[0][1](fi+1);
            fine(fk  ,fj  ,fi) = ccval - gx1c*dfx1*(fsa01 + fsa11)/csarea
                                       - gx2c*dfx2*(fsa10 + fsa11)/csarea;
            fine(fk  ,fj,fi+1) = ccval + gx1c*dfx1*(fsa00 + fsa10)/csarea
                                       - gx2c*dfx2*(fsa10 + fsa11)/csarea;
            fine(fk,fj+1  ,fi) = ccval - gx1c*dfx1*(fsa01 + fsa11)/csarea
                                       + gx2c*dfx2*(fsa00 + fsa01)/csarea;
            fine(fk,fj+1,fi+1) = ccval + gx1c*dfx1*(fsa00 + fsa10)/csarea
                                       + gx2c*dfx2*(fsa00 + fsa01)/csarea;
          }
        }
      }
    } else {
      for (int k=sk; k<=ek; k++) {
        int fk = (k - pmb->cks)*2 + pmb->ks;
        for (int j=sj; j<=ej; j++) {
          int fj = (j - pmb->cjs)*2 + pmb->js;
          const Real& x2m = pcoarsec->x2s3(j-1);
          const Real& x2c = pcoarsec->x2s3(j);
          const Real& x2p = pcoarsec->x2s3(j+1);
          Real dx2m = x2c - x2m;
          Real dx2p = x2p - x2c;
          const Real& fx2m = pco->x2s3(fj);
          const Real& fx2p = pco->x2s3(fj+1);
          for (int i=si; i<=ei; i++) {
            int fi = (i - pmb->cis)*2 + pmb->is;
            const Real& x1m = pcoarsec->x1s3(i-1);
            const Real& x1c = pcoarsec->x1s3(i);
            const Real& x1p = pcoarsec->x1s3(i+1);
            Real dx1m = x1c - x1m;
            Real dx1p = x1p - x1c;
            const Real& fx1m = pco->x1s3(fi);
            const Real& fx1p = pco->x1s3(fi+1);
            Real ccval = coarse(k,j,i);

            Real gx1m = (ccval - coarse(k,j,i-1))/dx1m;
            Real gx1p = (coarse(k,j,i+1) - ccval)/dx1p;
            Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*std::min(std::abs(gx1m),
                                                             std::abs(gx1p));
            Real gx2m = (ccval - coarse(k,j-1,i))/dx2m;
            Real gx2p = (coarse(k,j+1,i) - ccval)/dx2p;
            Real gx2c = 0.5*(SIGN(gx2m) + SIGN(gx2p))*std::min(std::abs(gx2m),
                                                             std::abs(gx2p));
            fine(fk,fj  ,fi  ) = ccval - gx1c*(x1c - fx1m) - gx2c*(x2c - fx2m);
            fine(fk,fj  ,fi+1) = ccval + gx1c*(fx1p - x1c) - gx2c*(x2c - fx2m);
            fine(fk,fj+1,fi  ) = ccval - gx1c*(x1c - fx1m) + gx2c*(fx2p - x2c);
            fine(fk,fj+1,fi+1) = ccval + gx1c*(fx1p - x1c) + gx2c*(fx2p - x2c);
          }
        }
      }
    }
  } else if (pmb->block_size.nx2 > 1) {
    int k = pmb->cks, fk = pmb->ks;
    for (int j=sj; j<=ej; j++) {
      int fj = (j - pmb->cjs)*2 + pmb->js;
      const Real& x2m = pcoarsec->x2s3(j-1);
      const Real& x2c = pcoarsec->x2s3(j);
      const Real& x2p = pcoarsec->x2s3(j+1);
      Real dx2m = x2c - x2m;
      Real dx2p = x2p - x2c;
      const Real& fx2m = pco->x2s3(fj);
      const Real& fx2p = pco->x2s3(fj+1);
      Real dx2fm = x2c - fx2m;
      Real dx2fp = fx2p - x2c;
      for (int i=si; i<=ei; i++) {
        int fi = (i - pmb->cis)*2 + pmb->is;
        const Real& x1m = pcoarsec->x1s3(i-1);
        const Real& x1c = pcoarsec->x1s3(i);
        const Real& x1p = pcoarsec->x1s3(i+1);
        Real dx1m = x1c - x1m;
        Real dx1p = x1p - x1c;
        const Real& fx1m = pco->x1s3(fi);
        const Real& fx1p = pco->x1s3(fi+1);
        Real dx1fm = x1c - fx1m;
        Real dx1fp = fx1p - x1c;
        Real ccval = coarse(k,j,i);

        // calculate 2D gradients using the minmod limiter
        Real gx1m = (ccval - coarse(k,j,i-1))/dx1m;
        Real gx1p = (coarse(k,j,i+1) - ccval)/dx1p;
        Real gx1c = 0.5*(SIGN(gx1m) + SIGN(gx1p))*std::min(std::abs(gx1m),
                                                           std::abs(gx1p));
        Real gx2m = (ccval - coarse(k,j-1,i))/dx2m;
        Real gx2p = (coarse(k,j+1,i) - ccval)/dx2p;
        Real gx2c = 0.5*(SIGN(gx2m) + SIGN(gx2p))*std::min(std::abs(gx2m),
                                                           std::abs(gx2p));

        // interpolate on to the finer grid
        fine(fk,fj  ,fi  ) = fine(fk+1,fj  ,fi  ) = ccval - gx1c*dx1fm-gx2c*dx2fm;
        fine(fk,fj  ,fi+1) = fine(fk+1,fj  ,fi+1) = ccval + gx1c*dx1fp-gx2c*dx2fm;
        fine(fk,fj+1,fi  ) = fine(fk+1,fj+1,fi  ) = ccval - gx1c*dx1fm+gx2c*dx2fp;
        fine(fk,fj+1,fi+1) = fine(fk+1,fj+1,fi+1) = ccval + gx1c*dx1fp+gx2c*dx2fp;
      }
    }
  } else {
    for (int i=si; i<=ei; i++) {
      int fi = (i - pmb->cis)*2 + pmb->is;
      Real gxm = (coarse(0,0,i)   - coarse(0,0,i-1))
                 / (pcoarsec->x1s3(i) - pcoarsec->x1s3(i-1));
      Real gxp = (coarse(0,0,i+1) - coarse(0,0,i))
                 / (pcoarsec->x1s3(i+1) - pcoarsec->x1s3(i));
      Real gxc = 0.5*(SIGN(gxm) + SIGN(gxp))*std::min(std::abs(gxm),
                                                      std::abs(gxp));
      fine(0,0,fi  ) = fine(1,0,fi  )
                     = coarse(0,0,i) - gxc*(pcoarsec->x1s3(i) - pco->x1s3(fi));
      fine(0,0,fi+1) = fine(1,0,fi+1)
                     = coarse(0,0,i) + gxc*(pco->x1s3(fi+1) - pcoarsec->x1s3(i));
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::ProlongateInternalField(FaceField &fine,
//!                          int si, int ei, int sj, int ej, int sk, int ek)
//! \brief prolongate the internal face-centered fields

void MeshRefinement::ProlongateInternalField(
    FaceField &fine, int si, int ei, int sj, int ej, int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  Coordinates *pco = pmb->pcoord;
  int fsi = (si - pmb->cis)*2 + pmb->is, fei = (ei - pmb->cis)*2 + pmb->is + 1;
  if (pmb->block_size.nx3 > 1) {
    for (int k=sk; k<=ek; k++) {
      int fk = (k - pmb->cks)*2 + pmb->ks;
      for (int j=sj; j<=ej; j++) {
        int fj = (j - pmb->cjs)*2 + pmb->js;
        pco->Face1Area(fk,   fj,   fsi, fei+1, sarea_x1_[0][0]);
        pco->Face1Area(fk,   fj+1, fsi, fei+1, sarea_x1_[0][1]);
        pco->Face1Area(fk+1, fj,   fsi, fei+1, sarea_x1_[1][0]);
        pco->Face1Area(fk+1, fj+1, fsi, fei+1, sarea_x1_[1][1]);
        pco->Face2Area(fk,   fj,   fsi, fei,   sarea_x2_[0][0]);
        pco->Face2Area(fk,   fj+1, fsi, fei,   sarea_x2_[0][1]);
        pco->Face2Area(fk,   fj+2, fsi, fei,   sarea_x2_[0][2]);
        pco->Face2Area(fk+1, fj,   fsi, fei,   sarea_x2_[1][0]);
        pco->Face2Area(fk+1, fj+1, fsi, fei,   sarea_x2_[1][1]);
        pco->Face2Area(fk+1, fj+2, fsi, fei,   sarea_x2_[1][2]);
        pco->Face3Area(fk,   fj,   fsi, fei,   sarea_x3_[0][0]);
        pco->Face3Area(fk,   fj+1, fsi, fei,   sarea_x3_[0][1]);
        pco->Face3Area(fk+1, fj,   fsi, fei,   sarea_x3_[1][0]);
        pco->Face3Area(fk+1, fj+1, fsi, fei,   sarea_x3_[1][1]);
        pco->Face3Area(fk+2, fj,   fsi, fei,   sarea_x3_[2][0]);
        pco->Face3Area(fk+2, fj+1, fsi, fei,   sarea_x3_[2][1]);
        for (int i=si; i<=ei; i++) {
          int fi = (i - pmb->cis)*2 + pmb->is;
          Real Uxx = 0.0, Vyy = 0.0, Wzz = 0.0;
          Real Uxyz = 0.0, Vxyz = 0.0, Wxyz = 0.0;
#pragma unroll
          for (int jj=0; jj<2; jj++) {
            int js = 2*jj - 1, fjj = fj + jj, fjp = fj + 2*jj;
#pragma unroll
            for (int ii=0; ii<2; ii++) {
              int is = 2*ii - 1, fii = fi + ii, fip = fi + 2*ii;
              Uxx += is*(js*(fine.x2f(fk  ,fjp,fii)*sarea_x2_[0][2*jj](fii) +
                             fine.x2f(fk+1,fjp,fii)*sarea_x2_[1][2*jj](fii))
                         +(fine.x3f(fk+2,fjj,fii)*sarea_x3_[2][  jj](fii) -
                           fine.x3f(fk  ,fjj,fii)*sarea_x3_[0][  jj](fii)));
              Vyy += js*(   (fine.x3f(fk+2,fjj,fii)*sarea_x3_[2][  jj](fii) -
                             fine.x3f(fk  ,fjj,fii)*sarea_x3_[0][  jj](fii))
                            +is*(fine.x1f(fk  ,fjj,fip)*sarea_x1_[0][  jj](fip) +
                                 fine.x1f(fk+1,fjj,fip)*sarea_x1_[1][  jj](fip)));
              Wzz +=     is*(fine.x1f(fk+1,fjj,fip)*sarea_x1_[1][  jj](fip) -
                             fine.x1f(fk  ,fjj,fip)*sarea_x1_[0][  jj](fip))
                         +js*(fine.x2f(fk+1,fjp,fii)*sarea_x2_[1][2*jj](fii) -
                              fine.x2f(fk  ,fjp,fii)*sarea_x2_[0][2*jj](fii));
              Uxyz += is*js*(fine.x1f(fk+1,fjj,fip)*sarea_x1_[1][  jj](fip) -
                             fine.x1f(fk  ,fjj,fip)*sarea_x1_[0][  jj](fip));
              Vxyz += is*js*(fine.x2f(fk+1,fjp,fii)*sarea_x2_[1][2*jj](fii) -
                             fine.x2f(fk  ,fjp,fii)*sarea_x2_[0][2*jj](fii));
              Wxyz += is*js*(fine.x3f(fk+2,fjj,fii)*sarea_x3_[2][  jj](fii) -
                             fine.x3f(fk  ,fjj,fii)*sarea_x3_[0][  jj](fii));
            }
          }
          Real Sdx1 = SQR(pco->dx1f(fi) + pco->dx1f(fi+1));
          Real Sdx2 = SQR(pco->GetEdge2Length(fk+1,fj,fi+1) +
                          pco->GetEdge2Length(fk+1,fj+1,fi+1));
          Real Sdx3 = SQR(pco->GetEdge3Length(fk,fj+1,fi+1) +
                          pco->GetEdge3Length(fk+1,fj+1,fi+1));
          Uxx *= 0.125; Vyy *= 0.125; Wzz *= 0.125;
          Uxyz *= 0.125/(Sdx2 + Sdx3);
          Vxyz *= 0.125/(Sdx1 + Sdx3);
          Wxyz *= 0.125/(Sdx1 + Sdx2);
          fine.x1f(fk  ,fj  ,fi+1) =
              (0.5*(fine.x1f(fk  ,fj  ,fi  )*sarea_x1_[0][0](fi  ) +
                    fine.x1f(fk  ,fj  ,fi+2)*sarea_x1_[0][0](fi+2))
               + Uxx - Sdx3*Vxyz - Sdx2*Wxyz) /sarea_x1_[0][0](fi+1);
          fine.x1f(fk  ,fj+1,fi+1) =
              (0.5*(fine.x1f(fk  ,fj+1,fi  )*sarea_x1_[0][1](fi  ) +
                    fine.x1f(fk  ,fj+1,fi+2)*sarea_x1_[0][1](fi+2))
               + Uxx - Sdx3*Vxyz + Sdx2*Wxyz) /sarea_x1_[0][1](fi+1);
          fine.x1f(fk+1,fj  ,fi+1) =
              (0.5*(fine.x1f(fk+1,fj  ,fi  )*sarea_x1_[1][0](fi  ) +
                    fine.x1f(fk+1,fj  ,fi+2)*sarea_x1_[1][0](fi+2))
               + Uxx + Sdx3*Vxyz - Sdx2*Wxyz) /sarea_x1_[1][0](fi+1);
          fine.x1f(fk+1,fj+1,fi+1) =
              (0.5*(fine.x1f(fk+1,fj+1,fi  )*sarea_x1_[1][1](fi  ) +
                    fine.x1f(fk+1,fj+1,fi+2)*sarea_x1_[1][1](fi+2))
               + Uxx + Sdx3*Vxyz + Sdx2*Wxyz) /sarea_x1_[1][1](fi+1);

          fine.x2f(fk  ,fj+1,fi  ) =
              (0.5*(fine.x2f(fk  ,fj  ,fi  )*sarea_x2_[0][0](fi  ) +
                    fine.x2f(fk  ,fj+2,fi  )*sarea_x2_[0][2](fi  ))
               + Vyy - Sdx3*Uxyz - Sdx1*Wxyz) /sarea_x2_[0][1](fi  );
          fine.x2f(fk  ,fj+1,fi+1) =
              (0.5*(fine.x2f(fk  ,fj  ,fi+1)*sarea_x2_[0][0](fi+1) +
                    fine.x2f(fk  ,fj+2,fi+1)*sarea_x2_[0][2](fi+1))
               + Vyy - Sdx3*Uxyz + Sdx1*Wxyz) /sarea_x2_[0][1](fi+1);
          fine.x2f(fk+1,fj+1,fi  ) =
              (0.5*(fine.x2f(fk+1,fj  ,fi  )*sarea_x2_[1][0](fi  ) +
                    fine.x2f(fk+1,fj+2,fi  )*sarea_x2_[1][2](fi  ))
               + Vyy + Sdx3*Uxyz - Sdx1*Wxyz) /sarea_x2_[1][1](fi  );
          fine.x2f(fk+1,fj+1,fi+1) =
              (0.5*(fine.x2f(fk+1,fj  ,fi+1)*sarea_x2_[1][0](fi+1) +
                    fine.x2f(fk+1,fj+2,fi+1)*sarea_x2_[1][2](fi+1))
               + Vyy + Sdx3*Uxyz + Sdx1*Wxyz) /sarea_x2_[1][1](fi+1);

          fine.x3f(fk+1,fj  ,fi  ) =
              (0.5*(fine.x3f(fk+2,fj  ,fi  )*sarea_x3_[2][0](fi  ) +
                    fine.x3f(fk  ,fj  ,fi  )*sarea_x3_[0][0](fi  ))
               + Wzz - Sdx2*Uxyz - Sdx1*Vxyz) /sarea_x3_[1][0](fi  );
          fine.x3f(fk+1,fj  ,fi+1) =
              (0.5*(fine.x3f(fk+2,fj  ,fi+1)*sarea_x3_[2][0](fi+1) +
                    fine.x3f(fk  ,fj  ,fi+1)*sarea_x3_[0][0](fi+1))
               + Wzz - Sdx2*Uxyz + Sdx1*Vxyz) /sarea_x3_[1][0](fi+1);
          fine.x3f(fk+1,fj+1,fi  ) =
              (0.5*(fine.x3f(fk+2,fj+1,fi  )*sarea_x3_[2][1](fi  ) +
                    fine.x3f(fk  ,fj+1,fi  )*sarea_x3_[0][1](fi  ))
               + Wzz + Sdx2*Uxyz - Sdx1*Vxyz) /sarea_x3_[1][1](fi  );
          fine.x3f(fk+1,fj+1,fi+1) =
              (0.5*(fine.x3f(fk+2,fj+1,fi+1)*sarea_x3_[2][1](fi+1) +
                    fine.x3f(fk  ,fj+1,fi+1)*sarea_x3_[0][1](fi+1))
               + Wzz + Sdx2*Uxyz + Sdx1*Vxyz) /sarea_x3_[1][1](fi+1);
        }
      }
    }
  } else if (pmb->block_size.nx2 > 1) {
    int fk = pmb->ks;
    for (int j=sj; j<=ej; j++) {
      int fj = (j - pmb->cjs)*2 + pmb->js;
      pco->Face1Area(fk,   fj,   fsi, fei+1, sarea_x1_[0][0]);
      pco->Face1Area(fk,   fj+1, fsi, fei+1, sarea_x1_[0][1]);
      pco->Face2Area(fk,   fj,   fsi, fei,   sarea_x2_[0][0]);
      pco->Face2Area(fk,   fj+1, fsi, fei,   sarea_x2_[0][1]);
      pco->Face2Area(fk,   fj+2, fsi, fei,   sarea_x2_[0][2]);
      for (int i=si; i<=ei; i++) {
        int fi = (i - pmb->cis)*2 + pmb->is;
        Real tmp1 = 0.25*(fine.x2f(fk,fj+2,fi+1)*sarea_x2_[0][2](fi+1)
                          - fine.x2f(fk,fj,  fi+1)*sarea_x2_[0][0](fi+1)
                          - fine.x2f(fk,fj+2,fi  )*sarea_x2_[0][2](fi  )
                          + fine.x2f(fk,fj,  fi  )*sarea_x2_[0][0](fi  ));
        Real tmp2 = 0.25*(fine.x1f(fk,fj,  fi  )*sarea_x1_[0][0](fi  )
                          - fine.x1f(fk,fj,  fi+2)*sarea_x1_[0][0](fi+2)
                          - fine.x1f(fk,fj+1,fi  )*sarea_x1_[0][1](fi  )
                          + fine.x1f(fk,fj+1,fi+2)*sarea_x1_[0][1](fi+2));
        fine.x1f(fk,fj  ,fi+1) =
            (0.5*(fine.x1f(fk,fj,  fi  )*sarea_x1_[0][0](fi  )
                  +fine.x1f(fk,fj,  fi+2)*sarea_x1_[0][0](fi+2)) + tmp1)
            /sarea_x1_[0][0](fi+1);
        fine.x1f(fk,fj+1,fi+1) =
            (0.5*(fine.x1f(fk,fj+1,fi  )*sarea_x1_[0][1](fi  )
                  +fine.x1f(fk,fj+1,fi+2)*sarea_x1_[0][1](fi+2)) + tmp1)
            /sarea_x1_[0][1](fi+1);
        fine.x2f(fk,fj+1,fi  ) =
            (0.5*(fine.x2f(fk,fj,  fi  )*sarea_x2_[0][0](fi  )
                  +fine.x2f(fk,fj+2,fi  )*sarea_x2_[0][2](fi  )) + tmp2)
            /sarea_x2_[0][1](fi  );
        fine.x2f(fk,fj+1,fi+1) =
            (0.5*(fine.x2f(fk,fj,  fi+1)*sarea_x2_[0][0](fi+1)
                  +fine.x2f(fk,fj+2,fi+1)*sarea_x2_[0][2](fi+1)) + tmp2)
            /sarea_x2_[0][1](fi+1);
      }
    }
  } else {
    pco->Face1Area(0, 0, fsi, fei+1, sarea_x1_[0][0]);
    for (int i=si; i<=ei; i++) {
      int fi = (i - pmb->cis)*2 + pmb->is;
      Real ph = sarea_x1_[0][0](fi)*fine.x1f(0,0,fi);
      fine.x1f(0,0,fi+1) = ph/sarea_x1_[0][0](fi+1);
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::CheckRefinementCondition()
//! \brief Check refinement criteria

void MeshRefinement::CheckRefinementCondition() {
  MeshBlock *pmb = pmy_block_;
  int ret = 0, aret = -1;
  refine_flag_ = 0;

  //! \todo **should be implemented later:**
  //! loop-over refinement criteria
  if (AMRFlag_ != nullptr)
    ret = AMRFlag_(pmb);
  aret = std::max(aret,ret);

  if (aret >= 0)
    deref_count_ = 0;
  if (aret > 0) {
    if (pmb->loc.level == pmb->pmy_mesh->max_level) {
      refine_flag_ = 0;
    } else {
      refine_flag_ = 1;
    }
  } else if (aret < 0) {
    if (pmb->loc.level == pmb->pmy_mesh->root_level) {
      refine_flag_ = 0;
      deref_count_ = 0;
    } else {
      deref_count_++;
      int ec = 0, js, je, ks, ke;
      if (pmb->block_size.nx2 > 1) {
        js = -1;
        je = 1;
      } else {
        js = 0;
        je = 0;
      }
      if (pmb->block_size.nx3 > 1) {
        ks = -1;
        ke = 1;
      } else {
        ks = 0;
        ke = 0;
      }
      for (int k=ks; k<=ke; k++) {
        for (int j=js; j<=je; j++) {
          for (int i=-1; i<=1; i++)
            if (pmb->pbval->nblevel[k+1][j+1][i+1]>pmb->loc.level) ec++;
        }
      }
      if (ec > 0) {
        refine_flag_ = 0;
      } else {
        if (deref_count_ >= deref_threshold_) {
          refine_flag_ = -1;
        } else {
          refine_flag_ = 0;
        }
      }
    }
  }
  return;
}

//! \todo (felker):
//! * consider merging w/ MeshBlock::pvars_cc, etc. See meshblock.cpp

int MeshRefinement::AddToRefinement(AthenaArray<Real> *pvar_cc,
                                     AthenaArray<Real> *pcoarse_cc) {
  pvars_cc_.push_back(std::make_tuple(pvar_cc, pcoarse_cc));
  return static_cast<int>(pvars_cc_.size() - 1);
}

int MeshRefinement::AddToRefinement(FaceField *pvar_fc, FaceField *pcoarse_fc) {
  pvars_fc_.push_back(std::make_tuple(pvar_fc, pcoarse_fc));
  return static_cast<int>(pvars_fc_.size() - 1);
}

//! Currently, only called in 2x functions in bvals_refine.cpp:
//! __________
//! - BoundaryValues::RestrictGhostCellsOnSameLevel()--- to perform additional
//! restriction on primitive Hydro standard/coarse arrays (only for GR) without changing
//! the var_cc/coarse_buf pointer members of the HydroBoundaryVariable.
//!
//! - BoundaryValues::ProlongateGhostCells()--- to ensure prolongation occurs on conserved
//! (not primitive) variable standard/coarse arrays for Hydro, PassiveScalars
//!
//! Should probably consolidate this function and std::vector of tuples with
//! BoundaryVariable interface ptr members. Too much independent switching of ptrs!
//! __________
//! Even though we currently do not have special GR functionality planned for
//! PassiveScalars::coarse_r_ like Hydro::coarse_prim_
//! (it is never transferred in Mesh::LoadBalancingAndAdaptiveMeshRefinement)
//! the physical (non-periodic) boundary functions will still apply only to the PRIMITIVE
//! scalar variable arrays, thus S/AMR demand
//! 1. AthenaArray<Real> PassiveScalars::coarse_r
//! 2. ability to switch (s, coarse_s) and (r, coarse_r) ptrs in MeshRefinement::bvals_cc_

void MeshRefinement::SetHydroRefinement(HydroBoundaryQuantity hydro_type) {
  //! \todo (felker):
  //! * make more general so it can be used as SetPassiveScalarsRefinement()
  //! * e.g. refer to "int Hydro::refinement_idx" instead of assuming that
  //!   the correct tuple is in the first vector entry
  Hydro *ph = pmy_block_->phydro;
  //! hard-coded assumption that, if multilevel, then Hydro is always present
  //! and enrolled in mesh refinement in the first pvars_cc_ vector entry
  switch (hydro_type) {
    case (HydroBoundaryQuantity::cons): {
      pvars_cc_.front() = std::make_tuple(&ph->u, &ph->coarse_cons_);
      break;
    }
    case (HydroBoundaryQuantity::prim): {
      pvars_cc_.front() = std::make_tuple(&ph->w, &ph->coarse_prim_);
      break;
    }
  }
  return;
}
