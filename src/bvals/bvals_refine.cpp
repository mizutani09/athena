//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file bvals_refine.cpp
//! \brief functions for prolongation and restriction at level boundaries
//!
//! SWITCHING BETWEEN PRIMITIVE VS. CONSERVED AND STANDARD VS. COARSE BUFFERS HERE:
//! -----------
//!
//! In both Mesh::Initialize and time_integartor.cpp, this wrapper function
//! ProlongateBoundaries expects to have Hydro (and passive scalar)-associated
//! BoundaryVariable objects with member pointers pointing to their CONSERVED VARIABLE
//! ARRAYS (standard and coarse buffers) by the time this function is called.
//!
//! E.g. in time_integrator.cpp, the PROLONG task is called after SEND_HYD, SETB_HYD,
//! SEND_SCLR, SETB_SCLR, all of which indepedently switch to their associated CONSERVED
//! VARIABLE ARRAYS and before CON2PRIM which switches to PRIMITIVE VARIABLE ARRAYS.
//!
//! However, this is currently not a strict requirement, since all below
//! MeshRefinement::Prolongate*() and Restrict*() calls refer directly to
//! MeshRefinement::pvars_cc_, pvars_fc_ vectors, NOT the var_cc, coarse_buf ptr members
//! of CellCenteredBoundaryVariable objects, e.g. And the first step in this function,
//! RestrictGhostCellsOnSameLevel, by default operates on the S/AMR-enrolled:
//! (u, coarse_cons) for Hydro and (s, coarse_s) for PassiveScalars
//! (also on (w, coarse_prim) for Hydro if GR):
//!
//! __________
//! There are three sets of variable pointers used in this file:
//! 1. BoundaryVariable pointer members: var_cc, coarse_buf
//!   - Only used in ApplyPhysicalBoundariesOnCoarseLevel()
//! 2. MeshRefinement tuples of pointers: pvars_cc_
//!   - Used in RestrictGhostCellsOnSameLevel() and ProlongateGhostCells()
//! 3. Hardcoded pointers through MeshBlock members (pmb->phydro->w, e.g. )
//!   - Used in ApplyPhysicalBoundariesOnCoarseLevel() and ProlongateGhostCells() where
//!     physical quantities are coupled through EquationOfState
//!
//! SUMMARY OF BELOW PTR CHANGES:
//! -----------
//! 1. RestrictGhostCellsOnSameLevel (MeshRefinement::pvars_cc)
//!   - change standard and coarse CONSERVED
//!     (also temporarily change to standard and coarse PRIMITIVE for GR simulations)
//! 2. ApplyPhysicalBoundariesOnCoarseLevel (CellCenteredBoundaryVariable::var_cc)
//!   - ONLY var_cc (var_fc) is changed to = coarse_buf, PRIMITIVE
//!     (automatically switches var_cc to standard and coarse_buf to coarse primitive
//!     arrays after fn returns)
//!
//! 3. ProlongateGhostCells (MeshRefinement::pvars_cc)
//!   - change to standard and coarse PRIMITIVE
//!     (automatically switches back to conserved variables at the end of fn)

// C headers

// C++ headers
#include <algorithm>  // min
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <vector>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../cr/cr.hpp"
#include "../eos/eos.hpp"
#include "../fld/fld.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../newton_raphson/Newton_Raphson.hpp"
#include "../nr_radiation/radiation.hpp"
#include "../scalars/scalars.hpp"
#include "../utils/nrfld_face_reconstruction.hpp"
#include "../utils/nrfld_prototype_flags.hpp"
#include "./bvals.hpp"
#include "cc/hydro/bvals_hydro.hpp"
#include "fc/bvals_fc.hpp"

//----------------------------------------------------------------------------------------
//! \fn void BoundaryValues::ProlongateBoundaries(const Real time, const Real dt,
//!                                       std::vector<BoundaryVariable *> bvars_subset)
//! \brief Prolongate boundaries
//!
//! \note
//! - temporarily hardcode Hydro and Field array access for the below switch
//!   around ApplyPhysicalBoundariesOnCoarseLevel()
//! - This hardcoded technique is also used to manually specify the coupling between
//!   physical variables in:
//!   - step 2, ApplyPhysicalBoundariesOnCoarseLevel():
//!     calls to W(U) and user BoundaryFunc
//!   - step 3, ProlongateGhostCells(): calls to calculate bcc and U(W)
//! - Additionally, pmr->SetHydroRefinement() is currently used in
//!   RestrictGhostCellsOnSameLevel() (GR) and ProlongateGhostCells() (always) to switch
//!   between conserved and primitive tuples in MeshRefinement::pvars_cc_, but this does
//!   not require ph, pf due to MeshRefinement::SetHydroRefinement(hydro_type)
//! - downcast BoundaryVariable pointers to known derived class pointer types:
//!   RTTI via dynamic_case

void BoundaryValues::ProlongateBoundaries(const Real time, const Real dt,
                                          std::vector<BoundaryVariable *> bvars_subset) {
  MeshBlock *pmb = pmy_block_;
  const int& mylevel = loc.level;

  // TODO(KGF): temporarily hardcode Hydro and Field array access for the below switch
  // around ApplyPhysicalBoundariesOnCoarseLevel()

  // This hardcoded technique is also used to manually specify the coupling between
  // physical variables in:
  // - step 2, ApplyPhysicalBoundariesOnCoarseLevel(): calls to W(U) and user BoundaryFunc
  // - step 3, ProlongateGhostCells(): calls to calculate bcc and U(W)

  // Additionally, pmr->SetHydroRefinement() is currently used in
  // RestrictGhostCellsOnSameLevel() (GR) and ProlongateGhostCells() (always) to switch
  // between conserved and primitive tuples in MeshRefinement::pvars_cc_, but this does
  // not require ph, pf due to MeshRefinement::SetHydroRefinement(hydro_type)

  // downcast BoundaryVariable pointers to known derived class pointer types:
  // RTTI via dynamic_case
  HydroBoundaryVariable *phbvar =
      dynamic_cast<HydroBoundaryVariable *>(bvars_main_int[0]);
  Hydro *ph = pmb->phydro;

  //CellCenteredBoundaryVariable *psbvar = nullptr;
  PassiveScalars *ps = nullptr;
  if (NSCALARS > 0) {
    ps = pmb->pscalars;
    // cannot assume the vector index:
    //psbvar = dynamic_cast<CellCenteredBoundaryVariable *>(bvars_main_int[???]);
  }

  FaceCenteredBoundaryVariable *pfbvar = nullptr;
  Field *pf = nullptr;
  if (MAGNETIC_FIELDS_ENABLED) {
    pf = pmb->pfield;
    pfbvar = dynamic_cast<FaceCenteredBoundaryVariable *>(bvars_main_int[1]);
  }

  // hard core assume that radiation boundary is just after hydro/MHD
  NRRadiation *pnrrad = nullptr;
  RadBoundaryVariable *pradbvar = nullptr;
  if ((NR_RADIATION_ENABLED|| IM_RADIATION_ENABLED)) {
    pnrrad = pmb->pnrrad;
    pradbvar = &(pnrrad->rad_bvar);
  }

  CosmicRay *pcr=nullptr;
  CellCenteredBoundaryVariable *pcrbvar = nullptr;
  if (CR_ENABLED) {
    pcr = pmb->pcr;
    pcrbvar = &(pcr->cr_bvar);
  }

  NewtonRaphson *pnr=nullptr;
  CellCenteredBoundaryVariable *pnr_bvar = nullptr;
  CellCenteredBoundaryVariable *pdeltabvar = nullptr;
  if (NRMGFLD_ENABLED) {
    pnr = pmb->pnr;
    pnr_bvar = &(pnr->nrbvar);
    pdeltabvar = &(pnr->delta_bvar);
  }

  // For each finer neighbor, to prolongate a boundary we need to fill one more cell
  // surrounding the boundary zone to calculate the slopes ("ghost-ghost zone"). 3x steps:
  for (int n=0; n<nneighbor; n++) {
    NeighborBlock& nb = neighbor[n];
    if (nb.snb.level >= mylevel) continue;
    // fill the required ghost-ghost zone
    int nis, nie, njs, nje, nks, nke;
    nis = std::max(nb.ni.ox1-1, -1);
    nie = std::min(nb.ni.ox1+1, 1);
    if (pmb->block_size.nx2 == 1) {
      njs = 0;
      nje = 0;
    } else {
      njs = std::max(nb.ni.ox2-1, -1);
      nje = std::min(nb.ni.ox2+1, 1);
    }

    if (pmb->block_size.nx3 == 1) {
      nks = 0;
      nke = 0;
    } else {
      nks = std::max(nb.ni.ox3-1, -1);
      nke = std::min(nb.ni.ox3+1, 1);
    }

    // Step 1. Apply necessary variable restrictions when ghost-ghost zone is on same lvl
    for (int nk=nks; nk<=nke; nk++) {
      for (int nj=njs; nj<=nje; nj++) {
        for (int ni=nis; ni<=nie; ni++) {
          int ntype = std::abs(ni) + std::abs(nj) + std::abs(nk);
          // skip myself or coarse levels; only the same level must be restricted
          if (ntype == 0 || nblevel[nk+1][nj+1][ni+1] != mylevel) continue;

          // this neighbor block is on the same level
          // and needs to be restricted for prolongation
          RestrictGhostCellsOnSameLevel(nb, nk, nj, ni);
        }
      }
    }

    // calculate the loop limits for the ghost zones
    int cn = pmb->cnghost - 1;
    int si, ei, sj, ej, sk, ek;
    if (nb.ni.ox1 == 0) {
      std::int64_t &lx1 = loc.lx1;
      si = pmb->cis, ei = pmb->cie;
      if ((lx1 & 1LL) == 0LL) ei += cn;
      else             si -= cn;
    } else if (nb.ni.ox1 > 0) { si = pmb->cie + 1,  ei = pmb->cie + cn;}
    else              si = pmb->cis-cn, ei = pmb->cis-1;
    if (nb.ni.ox2 == 0) {
      sj = pmb->cjs, ej = pmb->cje;
      if (pmb->block_size.nx2 > 1) {
        std::int64_t &lx2 = loc.lx2;
        if ((lx2 & 1LL) == 0LL) ej += cn;
        else             sj -= cn;
      }
    } else if (nb.ni.ox2 > 0) { sj = pmb->cje + 1,  ej = pmb->cje + cn;}
    else              sj = pmb->cjs-cn, ej = pmb->cjs-1;
    if (nb.ni.ox3 == 0) {
      sk = pmb->cks, ek = pmb->cke;
      if (pmb->block_size.nx3 > 1) {
        std::int64_t &lx3 = loc.lx3;
        if ((lx3 & 1LL) == 0LL) ek += cn;
        else             sk -= cn;
      }
    } else if (nb.ni.ox3 > 0) { sk = pmb->cke + 1,  ek = pmb->cke + cn;}
    else              sk = pmb->cks-cn, ek = pmb->cks-1;

    // (temp workaround) to automatically call all BoundaryFunction_[] on coarse_prim/b
    // instead of previous targets var_cc=cons, var_fc=b
    phbvar->var_cc = &(ph->coarse_prim_);
    if (MAGNETIC_FIELDS_ENABLED)
      pfbvar->var_fc = &(pf->coarse_b_);
    if (NSCALARS > 0) {
      ps = pmb->pscalars;
      ps->sbvar.var_cc = &(ps->coarse_r_);
    }

    if ((NR_RADIATION_ENABLED|| IM_RADIATION_ENABLED))
      pradbvar->var_cc = &(pnrrad->coarse_ir_);

    if (CR_ENABLED)
      pcrbvar->var_cc = &(pcr->coarse_cr_);

    if (NRMGFLD_ENABLED) {
      pnr_bvar->var_cc = &(pnr->coarse_u_);
      pdeltabvar->var_cc = &(pnr->coarse_delta_u_);
    }

    // Step 2. Re-apply physical boundaries on the coarse boundary:
    ApplyPhysicalBoundariesOnCoarseLevel(nb, time, dt, si, ei, sj, ej, sk, ek,
                                         bvars_subset);

    // (temp workaround) swap BoundaryVariable var_cc/fc to standard primitive variable
    // arrays (not coarse) from coarse primitive variables arrays
    phbvar->var_cc = &(ph->w);
    if (MAGNETIC_FIELDS_ENABLED)
      pfbvar->var_fc = &(pf->b);
    if (NSCALARS > 0) {
      ps = pmb->pscalars;
      ps->sbvar.var_cc = &(ps->r);
    }

    if ((NR_RADIATION_ENABLED|| IM_RADIATION_ENABLED))
      pradbvar->var_cc = &(pnrrad->ir);

    if (CR_ENABLED)
      pcrbvar->var_cc = &(pcr->u_cr);

    if (NRMGFLD_ENABLED) {
      pnr_bvar->var_cc = &(pnr->u_);
      pdeltabvar->var_cc = &(pnr->delta_u_);
    }

    // Step 3. Finally, the ghost-ghost zones are ready for prolongation:
    ProlongateGhostCells(nb, si, ei, sj, ej, sk, ek);
  } // end loop over nneighbor
  return;
}


void BoundaryValues::ProlongateFLDBoundaries(const Real time, const Real dt) {
  MeshBlock *pmb = pmy_block_;
  const int& mylevel = loc.level;

  FLD *prfld=nullptr;
  CellCenteredBoundaryVariable *pfldbvar = nullptr;
  if (NRMGFLD_ENABLED) {
    prfld = pmb->prfld;
    pfldbvar = &(prfld->u_rad_fldbvar);
  }

  // For each finer neighbor, to prolongate a boundary we need to fill one more cell
  // surrounding the boundary zone to calculate the slopes ("ghost-ghost zone"). 3x steps:
  for (int n=0; n<nneighbor; n++) {
    NeighborBlock& nb = neighbor[n];
    if (nb.snb.level >= mylevel) continue;
    // fill the required ghost-ghost zone
    int nis, nie, njs, nje, nks, nke;
    nis = std::max(nb.ni.ox1-1, -1);
    nie = std::min(nb.ni.ox1+1, 1);
    if (pmb->block_size.nx2 == 1) {
      njs = 0;
      nje = 0;
    } else {
      njs = std::max(nb.ni.ox2-1, -1);
      nje = std::min(nb.ni.ox2+1, 1);
    }

    if (pmb->block_size.nx3 == 1) {
      nks = 0;
      nke = 0;
    } else {
      nks = std::max(nb.ni.ox3-1, -1);
      nke = std::min(nb.ni.ox3+1, 1);
    }

    // Step 1. Apply necessary variable restrictions when ghost-ghost zone is on same lvl
    for (int nk=nks; nk<=nke; nk++) {
      for (int nj=njs; nj<=nje; nj++) {
        for (int ni=nis; ni<=nie; ni++) {
          int ntype = std::abs(ni) + std::abs(nj) + std::abs(nk);
          // skip myself or coarse levels; only the same level must be restricted
          if (ntype == 0 || nblevel[nk+1][nj+1][ni+1] != mylevel) continue;

          // this neighbor block is on the same level
          // and needs to be restricted for prolongation
          RestrictFLDGhostCellsOnSameLevel(nb, nk, nj, ni);
        }
      }
    }

    // calculate the loop limits for the ghost zones
    int cn = pmb->cnghost - 1;
    int si, ei, sj, ej, sk, ek;
    if (nb.ni.ox1 == 0) {
      std::int64_t &lx1 = loc.lx1;
      si = pmb->cis, ei = pmb->cie;
      if ((lx1 & 1LL) == 0LL) ei += cn;
      else             si -= cn;
    } else if (nb.ni.ox1 > 0) { si = pmb->cie + 1,  ei = pmb->cie + cn;}
    else              si = pmb->cis-cn, ei = pmb->cis-1;
    if (nb.ni.ox2 == 0) {
      sj = pmb->cjs, ej = pmb->cje;
      if (pmb->block_size.nx2 > 1) {
        std::int64_t &lx2 = loc.lx2;
        if ((lx2 & 1LL) == 0LL) ej += cn;
        else             sj -= cn;
      }
    } else if (nb.ni.ox2 > 0) { sj = pmb->cje + 1,  ej = pmb->cje + cn;}
    else              sj = pmb->cjs-cn, ej = pmb->cjs-1;
    if (nb.ni.ox3 == 0) {
      sk = pmb->cks, ek = pmb->cke;
      if (pmb->block_size.nx3 > 1) {
        std::int64_t &lx3 = loc.lx3;
        if ((lx3 & 1LL) == 0LL) ek += cn;
        else             sk -= cn;
      }
    } else if (nb.ni.ox3 > 0) { sk = pmb->cke + 1,  ek = pmb->cke + cn;}
    else              sk = pmb->cks-cn, ek = pmb->cks-1;

    if (NRMGFLD_ENABLED)
      pfldbvar->var_cc = &(prfld->coarse_u_rad);

    // Step 2. Re-apply physical boundaries on the coarse boundary:
    ApplyFLDPhysicalBoundariesOnCoarseLevel(nb, time, dt, si, ei, sj, ej, sk, ek);

    if (NRMGFLD_ENABLED)
      pfldbvar->var_cc = &(prfld->u_rad);

    // Step 3. Finally, the ghost-ghost zones are ready for prolongation:
    ProlongateFLDGhostCells(nb, si, ei, sj, ej, sk, ek);
  } // end loop over nneighbor
  return;
}


//----------------------------------------------------------------------------------------
//! \fn void BoundaryValues::RestrictGhostCellsOnSameLevel(const NeighborBlock& nb,
//!                                                        int nk, int nj, int ni)
//! \brief Restrict ghost cells on same level
void BoundaryValues::RestrictGhostCellsOnSameLevel(const NeighborBlock& nb, int nk,
                                                   int nj, int ni) {
  MeshBlock *pmb = pmy_block_;
  MeshRefinement *pmr = pmb->pmr;

  int ris, rie, rjs, rje, rks, rke;
  if (ni == 0) {
    ris = pmb->cis, rie = pmb->cie;
    if (nb.ni.ox1 == 1)       ris = pmb->cie;
    else if (nb.ni.ox1 == -1) rie = pmb->cis;
  } else if (ni == 1) {
    ris = pmb->cie + 1, rie = pmb->cie + 1;
  } else { //(ni ==  - 1)
    ris = pmb->cis - 1, rie = pmb->cis - 1;
  }
  if (nj == 0) {
    rjs = pmb->cjs, rje = pmb->cje;
    if (nb.ni.ox2 == 1)       rjs = pmb->cje;
    else if (nb.ni.ox2 == -1) rje = pmb->cjs;
  } else if (nj == 1) {
    rjs = pmb->cje + 1, rje = pmb->cje + 1;
  } else { //(nj == -1)
    rjs = pmb->cjs - 1, rje = pmb->cjs - 1;
  }
  if (nk == 0) {
    rks = pmb->cks, rke = pmb->cke;
    if (nb.ni.ox3 == 1)       rks = pmb->cke;
    else if (nb.ni.ox3 == -1) rke = pmb->cks;
  } else if (nk == 1) {
    rks = pmb->cke + 1, rke = pmb->cke + 1;
  } else { //(nk == -1)
    rks = pmb->cks - 1, rke = pmb->cks - 1;
  }

  for (auto cc_pair : pmr->pvars_cc_) {
    AthenaArray<Real> *var_cc = std::get<0>(cc_pair);
    AthenaArray<Real> *coarse_cc = std::get<1>(cc_pair);
    int nu = var_cc->GetDim4() - 1;
    pmb->pmr->RestrictCellCenteredValues(*var_cc, *coarse_cc, 0, nu,
                                         ris, rie, rjs, rje, rks, rke);
  }
  // (unique to Hydro) also restrict primitive values in ghost zones when GR + multilevel
  if (GENERAL_RELATIVITY) {
    pmr->SetHydroRefinement(HydroBoundaryQuantity::prim);
    auto cc_pair = pmr->pvars_cc_.front();
    AthenaArray<Real> *var_cc = std::get<0>(cc_pair);
    AthenaArray<Real> *coarse_cc = std::get<1>(cc_pair);
    int nu = var_cc->GetDim4() - 1;
    pmb->pmr->RestrictCellCenteredValues(*var_cc, *coarse_cc, 0, nu,
                                         ris, rie, rjs, rje, rks, rke);
    pmr->SetHydroRefinement(HydroBoundaryQuantity::cons);
  }

  for (auto fc_pair : pmr->pvars_fc_) {
    FaceField *var_fc = std::get<0>(fc_pair);
    FaceField *coarse_fc = std::get<1>(fc_pair);
    const int& mylevel = loc.level;
    int rs = ris, re = rie + 1;
    if (rs == pmb->cis   && nblevel[nk+1][nj+1][ni  ] < mylevel) rs++;
    if (re == pmb->cie+1 && nblevel[nk+1][nj+1][ni+2] < mylevel) re--;
    pmr->RestrictFieldX1((*var_fc).x1f, (*coarse_fc).x1f, rs, re, rjs, rje, rks,
                         rke);
    if (pmb->block_size.nx2 > 1) {
      rs = rjs, re = rje + 1;
      if (rs == pmb->cjs   && nblevel[nk+1][nj  ][ni+1] < mylevel) rs++;
      if (re == pmb->cje+1 && nblevel[nk+1][nj+2][ni+1] < mylevel) re--;
      pmr->RestrictFieldX2((*var_fc).x2f, (*coarse_fc).x2f, ris, rie, rs, re, rks,
                           rke);
    } else { // 1D
      pmr->RestrictFieldX2((*var_fc).x2f, (*coarse_fc).x2f, ris, rie, rjs, rje, rks,
                           rke);
      for (int i=ris; i<=rie; i++)
        (*coarse_fc).x2f(rks,rjs+1,i) = (*coarse_fc).x2f(rks,rjs,i);
    }
    if (pmb->block_size.nx3 > 1) {
      rs = rks, re =  rke + 1;
      if (rs == pmb->cks   && nblevel[nk  ][nj+1][ni+1] < mylevel) rs++;
      if (re == pmb->cke+1 && nblevel[nk+2][nj+1][ni+1] < mylevel) re--;
      pmr->RestrictFieldX3((*var_fc).x3f, (*coarse_fc).x3f, ris, rie, rjs, rje, rs,
                           re);
    } else { // 1D or 2D
      pmr->RestrictFieldX3((*var_fc).x3f, (*coarse_fc).x3f, ris, rie, rjs, rje, rks,
                           rke);
      for (int j=rjs; j<=rje; j++) {
        for (int i=ris; i<=rie; i++)
          (*coarse_fc).x3f(rks+1,j,i) = (*coarse_fc).x3f(rks,j,i);
      }
    }
  } // end loop over pvars_fc_

  if ((NR_RADIATION_ENABLED|| IM_RADIATION_ENABLED)) {
    NRRadiation *pnrrad=pmb->pnrrad;
    AthenaArray<Real> *var_cc = pnrrad->rad_bvar.var_cc;
    AthenaArray<Real> *coarse_cc = pnrrad->rad_bvar.coarse_buf;
    int nu= var_cc->GetDim1() - 1;
    pmr->RestrictCellCenteredValues(*var_cc, *coarse_cc, -1, 0, nu,
                                         ris, rie, rjs, rje, rks, rke);
  }
  return;
}


//----------------------------------------------------------------------------------------
//! \fn void BoundaryValues::RestrictFLDGhostCellsOnSameLevel(const NeighborBlock& nb,
//!                                                        int nk, int nj, int ni)
//! \brief Restrict ghost cells on same level for FLD advection
void BoundaryValues::RestrictFLDGhostCellsOnSameLevel(const NeighborBlock& nb, int nk,
                                                   int nj, int ni) {
  MeshBlock *pmb = pmy_block_;
  MeshRefinement *pmr = pmb->pmr;

  int ris, rie, rjs, rje, rks, rke;
  if (ni == 0) {
    ris = pmb->cis, rie = pmb->cie;
    if (nb.ni.ox1 == 1)       ris = pmb->cie;
    else if (nb.ni.ox1 == -1) rie = pmb->cis;
  } else if (ni == 1) {
    ris = pmb->cie + 1, rie = pmb->cie + 1;
  } else { //(ni ==  - 1)
    ris = pmb->cis - 1, rie = pmb->cis - 1;
  }
  if (nj == 0) {
    rjs = pmb->cjs, rje = pmb->cje;
    if (nb.ni.ox2 == 1)       rjs = pmb->cje;
    else if (nb.ni.ox2 == -1) rje = pmb->cjs;
  } else if (nj == 1) {
    rjs = pmb->cje + 1, rje = pmb->cje + 1;
  } else { //(nj == -1)
    rjs = pmb->cjs - 1, rje = pmb->cjs - 1;
  }
  if (nk == 0) {
    rks = pmb->cks, rke = pmb->cke;
    if (nb.ni.ox3 == 1)       rks = pmb->cke;
    else if (nb.ni.ox3 == -1) rke = pmb->cks;
  } else if (nk == 1) {
    rks = pmb->cke + 1, rke = pmb->cke + 1;
  } else { //(nk == -1)
    rks = pmb->cks - 1, rke = pmb->cks - 1;
  }

  // for (auto cc_pair : pmr->pvars_cc_) {
    FLD *prfld = pmb->prfld;
    auto cc_pair = pmr->pvars_cc_[prfld->refinement_idx];
    AthenaArray<Real> *var_cc = std::get<0>(cc_pair);
    AthenaArray<Real> *coarse_cc = std::get<1>(cc_pair);
    int nu = var_cc->GetDim4() - 1;
    pmb->pmr->RestrictCellCenteredValues(*var_cc, *coarse_cc, 0, nu,
                                         ris, rie, rjs, rje, rks, rke);
  // }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void BoundaryValues::ApplyPhysicalBoundariesOnCoarseLevel(
//!          const NeighborBlock& nb, const Real time, const Real dt,
//!          int si, int ei, int sj, int ej, int sk, int ek,
//!          std::vector<BoundaryVariable *> bvars_subset)
//! \brief physical boundaries
//!
//! \note temporarily hardcode Hydro and Field array access

void BoundaryValues::ApplyPhysicalBoundariesOnCoarseLevel(
    const NeighborBlock& nb, const Real time, const Real dt,
    int si, int ei, int sj, int ej, int sk, int ek,
    std::vector<BoundaryVariable *> bvars_subset) {
  MeshBlock *pmb = pmy_block_;
  MeshRefinement *pmr = pmb->pmr;

  // temporarily hardcode Hydro and Field array access:
  Hydro *ph = pmb->phydro;
  Field *pf = nullptr;
  if (MAGNETIC_FIELDS_ENABLED) {
    pf = pmb->pfield;
  }

  NRRadiation *pnrrad = nullptr;
  RadBoundaryVariable *pradbvar = nullptr;
  if ((NR_RADIATION_ENABLED|| IM_RADIATION_ENABLED)) {
    pnrrad = pmb->pnrrad;
    pradbvar = &(pnrrad->rad_bvar);
  }

  CosmicRay *pcr = nullptr;
  if (CR_ENABLED)
    pcr = pmb->pcr;

  // convert the ghost zone and ghost-ghost zones into primitive variables
  // this includes cell-centered field calculation
  int f1m = 0, f1p = 0, f2m = 0, f2p = 0, f3m = 0, f3p = 0;
  if (nb.ni.ox1 == 0) {
    if (nblevel[1][1][0] != -1) f1m = 1;
    if (nblevel[1][1][2] != -1) f1p = 1;
  } else {
    f1m = 1;
    f1p = 1;
  }
  if (pmb->block_size.nx2 > 1) {
    if (nb.ni.ox2 == 0) {
      if (nblevel[1][0][1] != -1) f2m = 1;
      if (nblevel[1][2][1] != -1) f2p = 1;
    } else {
      f2m = 1;
      f2p = 1;
    }
  }
  if (pmb->block_size.nx3 > 1) {
    if (nb.ni.ox3 == 0) {
      if (nblevel[0][1][1] != -1) f3m = 1;
      if (nblevel[2][1][1] != -1) f3p = 1;
    } else {
      f3m = 1;
      f3p = 1;
    }
  }

  //! \note (felker):
  //! - passing nullptrs (pf) if no MHD.
  //! - Might no longer be an issue to set pf=pmb->pfield even if no MHD.
  //! - Originally was a problem when dereferencing in order
  //!   to bind references to coarse_b_, coarse_bcc, since coarse_* are
  //!   no longer members of MeshRefinement that always exist (even if not allocated).

  // KGF: COUPLING OF QUANTITIES (must be manually specified)
  pmb->peos->ConservedToPrimitive(ph->coarse_cons_, ph->coarse_prim_,
                                  pf->coarse_b_, ph->coarse_prim_,
                                  pf->coarse_bcc_, pmr->pcoarsec,
                                  si-f1m, ei+f1p, sj-f2m, ej+f2p, sk-f3m, ek+f3p);
  if (NSCALARS > 0) {
    PassiveScalars *ps = pmb->pscalars;
    pmb->peos->PassiveScalarConservedToPrimitive(ps->coarse_s_, ph->coarse_cons_,
                                                 ps->coarse_r_, ps->coarse_r_,
                                                 pmr->pcoarsec,
                                                 si-f1m, ei+f1p, sj-f2m, ej+f2p,
                                                 sk-f3m, ek+f3p);
  }

  if (nb.ni.ox1 == 0) {
    if (apply_bndry_fn_[BoundaryFace::inner_x1]) {
      DispatchBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                pmb->cis, pmb->cie, sj, ej, sk, ek, 1,
                                ph->coarse_prim_, pf->coarse_b_,
                                pnrrad->coarse_ir_, pcr->coarse_cr_,
                                BoundaryFace::inner_x1,
                                bvars_subset);
    }
    if (apply_bndry_fn_[BoundaryFace::outer_x1]) {
      DispatchBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                pmb->cis, pmb->cie, sj, ej, sk, ek, 1,
                                ph->coarse_prim_, pf->coarse_b_,
                                pnrrad->coarse_ir_, pcr->coarse_cr_,
                                BoundaryFace::outer_x1,
                                bvars_subset);
    }
  }
  if (nb.ni.ox2 == 0 && pmb->block_size.nx2 > 1) {
    if (apply_bndry_fn_[BoundaryFace::inner_x2]) {
      DispatchBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                si, ei, pmb->cjs, pmb->cje, sk, ek, 1,
                                ph->coarse_prim_, pf->coarse_b_,
                                pnrrad->coarse_ir_, pcr->coarse_cr_,
                                BoundaryFace::inner_x2,
                                bvars_subset);
    }
    if ((NR_RADIATION_ENABLED|| IM_RADIATION_ENABLED) &&
           (block_bcs[BoundaryFace::inner_x2] != BoundaryFlag::block)) {
      if (pnrrad->rotate_theta == 1) {
        pradbvar->RotateHPi_InnerX2(time, dt, si, ei, pmb->cjs, sk, ek, 1);
      }
    }// end radiation

    if (apply_bndry_fn_[BoundaryFace::outer_x2]) {
      DispatchBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                si, ei, pmb->cjs, pmb->cje, sk, ek, 1,
                                ph->coarse_prim_, pf->coarse_b_,
                                pnrrad->coarse_ir_, pcr->coarse_cr_,
                                BoundaryFace::outer_x2,
                                bvars_subset);
    }
    if ((NR_RADIATION_ENABLED|| IM_RADIATION_ENABLED) &&
           (block_bcs[BoundaryFace::outer_x2] != BoundaryFlag::block)) {
      if (pnrrad->rotate_theta == 1) {
        pradbvar->RotateHPi_OuterX2(time, dt, si, ei, pmb->cje, sk, ek, 1);
      }
    }
  }
  if (nb.ni.ox3 == 0 && pmb->block_size.nx3 > 1) {
    if (apply_bndry_fn_[BoundaryFace::inner_x3]) {
      DispatchBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                si, ei, sj, ej, pmb->cks, pmb->cke, 1,
                                ph->coarse_prim_, pf->coarse_b_,
                                pnrrad->coarse_ir_, pcr->coarse_cr_,
                                BoundaryFace::inner_x3,
                                bvars_subset);
    }
    if ((NR_RADIATION_ENABLED|| IM_RADIATION_ENABLED) &&
        (block_bcs[BoundaryFace::inner_x3] != BoundaryFlag::block)) {
      if (pnrrad->rotate_phi == 1) {
        pradbvar->RotateHPi_InnerX3(time, dt, si, ei, sj, ej, pmb->cks, 1);
      } else if (pnrrad->rotate_phi == 2) {
        pradbvar->RotatePi_InnerX3(time, dt, si, ei, sj, ej, pmb->cks,1);
      }
    }// end radiation

    if (apply_bndry_fn_[BoundaryFace::outer_x3]) {
      DispatchBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                si, ei, sj, ej, pmb->cks, pmb->cke, 1,
                                ph->coarse_prim_, pf->coarse_b_,
                                pnrrad->coarse_ir_, pcr->coarse_cr_,
                                BoundaryFace::outer_x3,
                                bvars_subset);
    }
    if ((NR_RADIATION_ENABLED|| IM_RADIATION_ENABLED) &&
        (block_bcs[BoundaryFace::outer_x3] != BoundaryFlag::block)) {
      if (pnrrad->rotate_phi == 1) {
        pradbvar->RotateHPi_OuterX3(time, dt, si, ei, sj, ej, pmb->cke, 1);
      } else if (pnrrad->rotate_phi == 2) {
        pradbvar->RotatePi_OuterX3(time, dt, si, ei, sj, ej, pmb->cke, 1);
      }
    }
  }
  return;
}


void BoundaryValues::ApplyFLDPhysicalBoundariesOnCoarseLevel(
    const NeighborBlock& nb, const Real time, const Real dt,
    int si, int ei, int sj, int ej, int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  MeshRefinement *pmr = pmb->pmr;

  // temporarily hardcode Hydro and Field array access:
  Hydro *ph = pmb->phydro;
  FLD *prfld = prfld = pmb->prfld;

  if (nb.ni.ox1 == 0) {
    if (apply_bndry_fn_[BoundaryFace::inner_x1]) {
      DispatchFLDBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                pmb->cis, pmb->cie, sj, ej, sk, ek, 1,
                                ph->coarse_prim_, prfld->coarse_u_rad,
                                BoundaryFace::inner_x1);
    }
    if (apply_bndry_fn_[BoundaryFace::outer_x1]) {
      DispatchFLDBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                pmb->cis, pmb->cie, sj, ej, sk, ek, 1,
                                ph->coarse_prim_, prfld->coarse_u_rad,
                                BoundaryFace::outer_x1);
    }
  }
  if (nb.ni.ox2 == 0 && pmb->block_size.nx2 > 1) {
    if (apply_bndry_fn_[BoundaryFace::inner_x2]) {
      DispatchFLDBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                si, ei, pmb->cjs, pmb->cje, sk, ek, 1,
                                ph->coarse_prim_, prfld->coarse_u_rad,
                                BoundaryFace::inner_x2);
    }

    if (apply_bndry_fn_[BoundaryFace::outer_x2]) {
      DispatchFLDBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                si, ei, pmb->cjs, pmb->cje, sk, ek, 1,
                                ph->coarse_prim_, prfld->coarse_u_rad,
                                BoundaryFace::outer_x2);
    }
  }
  if (nb.ni.ox3 == 0 && pmb->block_size.nx3 > 1) {
    if (apply_bndry_fn_[BoundaryFace::inner_x3]) {
      DispatchFLDBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                si, ei, sj, ej, pmb->cks, pmb->cke, 1,
                                ph->coarse_prim_, prfld->coarse_u_rad,
                                BoundaryFace::inner_x3);
    }

    if (apply_bndry_fn_[BoundaryFace::outer_x3]) {
      DispatchFLDBoundaryFunctions(pmb, pmr->pcoarsec, time, dt,
                                si, ei, sj, ej, pmb->cks, pmb->cke, 1,
                                ph->coarse_prim_, prfld->coarse_u_rad,
                                BoundaryFace::outer_x3);
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \brief Set the nearest fine ghost from the coarse and fine cell centers.

void BoundaryValues::ApplyNRFLDTwoPointGhost(
    const NeighborBlock& nb, AthenaArray<Real>& fine,
    const AthenaArray<Real>& coarse) {
  MeshBlock *pmb = pmy_block_;
  if (nb.ni.type != NeighborConnect::face) return;
  const bool direction = &fine == &pmb->pnr->delta_u_;
  const AthenaArray<Real> &base_fine = direction ? pmb->pnr->u_ : fine;
  const AthenaArray<Real> &base_coarse = direction
      ? pmb->pnr->coarse_u_ : coarse;
  if (nb.ni.ox1 != 0) {
    const int fi = nb.ni.ox1 < 0 ? pmb->is : pmb->ie;
    const int gi = fi + nb.ni.ox1;
    const int ci = nb.ni.ox1 < 0 ? pmb->cis-1 : pmb->cie+1;
    for (int k=pmb->ks; k<=pmb->ke; ++k)
      for (int j=pmb->js; j<=pmb->je; ++j) {
        const int ck=pmb->cks+(k-pmb->ks)/2;
        const int cj=pmb->cjs+(j-pmb->js)/2;
        const int face=nb.ni.ox1<0 ? 0 : 1;
        const Real correction=NRFLDPrototype::TangentialReconstruction()
            ? ((NRFLDFaceReconstruction::CoarseTangentTrial()
                 || NRFLDFaceReconstruction::CubicNormalTrial()
                 || NRFLDFaceReconstruction::DirectFaceTrial())
               ? NRFLDFaceReconstruction::CoarseTangentialOffset(
                   coarse,pmb,face,k,j,fi)
               : NRFLDFaceReconstruction::PositiveTangentialOffset(
                   fine,base_fine,base_coarse,pmb,face,k,j,fi)) : 0.0;
        if (NRFLDFaceReconstruction::DirectFaceTrial()) {
          const int inner=fi-nb.ni.ox1;
          const Real second=NRFLDFaceReconstruction::CubicSecondCoarseValue(
              coarse,pmb,face,k,j,fi);
          fine(k,j,gi)=23.0/30.0*(coarse(ck,cj,ci)+correction)
                       -1.0/15.0*second+23.0/60.0*fine(k,j,fi)
                       -1.0/12.0*fine(k,j,inner);
        } else if (NRFLDFaceReconstruction::CubicNormalTrial()) {
          const int inner=fi-nb.ni.ox1;
          const Real second=NRFLDFaceReconstruction::CubicSecondCoarseValue(
              coarse,pmb,face,k,j,fi);
          fine(k,j,gi)=0.7*(coarse(ck,cj,ci)+correction)-0.05*second
                       +0.475*fine(k,j,fi)-0.125*fine(k,j,inner);
        } else if (NRFLDFaceReconstruction::FengQIFLambdaTrial()) {
          const Real f1=NRFLDFaceReconstruction::FengQIFLambdaFine(
              fine,pmb,face,k,j,fi,1);
          const Real f2=NRFLDFaceReconstruction::FengQIFLambdaFine(
              fine,pmb,face,k,j,fi,2);
          fine(k,j,gi)=8.0/15.0*coarse(ck,cj,ci)+2.0/3.0*f1-0.2*f2;
        } else if (NRFLDFaceReconstruction::FengQIFPiTrial()) {
          const int inner=fi-nb.ni.ox1;
          const Real offset=NRFLDFaceReconstruction::FengQIFPiCoarseOffset(
              coarse,pmb,face,k,j,fi);
          fine(k,j,gi)=8.0/15.0*(coarse(ck,cj,ci)+offset)
                       +2.0/3.0*fine(k,j,fi)-0.2*fine(k,j,inner);
        } else if (NRFLDFaceReconstruction::QuadraticNormalTrial()) {
          const int inner=fi-nb.ni.ox1;
          if (NRFLDFaceReconstruction::UseQuadraticNormalAtFace(
                  base_fine,base_coarse,pmb,face,k,j,fi)) {
            fine(k,j,gi)=0.75*fine(k,j,fi)+0.5*(coarse(ck,cj,ci)+correction)
                         -0.25*fine(k,j,inner);
          } else {
            const Real safe_offset=NRFLDFaceReconstruction::PositiveTangentialOffset(
                fine,base_fine,base_coarse,pmb,face,k,j,fi);
            fine(k,j,gi)=(fine(k,j,fi)+2.0*(coarse(ck,cj,ci)+safe_offset))/3.0;
          }
        } else {
          fine(k,j,gi)=(fine(k,j,fi)+2.0*(coarse(ck,cj,ci)+correction))/3.0;
        }
      }
  } else if (nb.ni.ox2 != 0) {
    const int fj = nb.ni.ox2 < 0 ? pmb->js : pmb->je;
    const int gj = fj + nb.ni.ox2;
    const int cj = nb.ni.ox2 < 0 ? pmb->cjs-1 : pmb->cje+1;
    for (int k=pmb->ks; k<=pmb->ke; ++k)
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        const int ck=pmb->cks+(k-pmb->ks)/2;
        const int ci=pmb->cis+(i-pmb->is)/2;
        const int face=nb.ni.ox2<0 ? 2 : 3;
        const Real correction=NRFLDPrototype::TangentialReconstruction()
            ? ((NRFLDFaceReconstruction::CoarseTangentTrial()
                 || NRFLDFaceReconstruction::CubicNormalTrial()
                 || NRFLDFaceReconstruction::DirectFaceTrial())
               ? NRFLDFaceReconstruction::CoarseTangentialOffset(
                   coarse,pmb,face,k,fj,i)
               : NRFLDFaceReconstruction::PositiveTangentialOffset(
                   fine,base_fine,base_coarse,pmb,face,k,fj,i)) : 0.0;
        if (NRFLDFaceReconstruction::DirectFaceTrial()) {
          const int inner=fj-nb.ni.ox2;
          const Real second=NRFLDFaceReconstruction::CubicSecondCoarseValue(
              coarse,pmb,face,k,fj,i);
          fine(k,gj,i)=23.0/30.0*(coarse(ck,cj,ci)+correction)
                       -1.0/15.0*second+23.0/60.0*fine(k,fj,i)
                       -1.0/12.0*fine(k,inner,i);
        } else if (NRFLDFaceReconstruction::CubicNormalTrial()) {
          const int inner=fj-nb.ni.ox2;
          const Real second=NRFLDFaceReconstruction::CubicSecondCoarseValue(
              coarse,pmb,face,k,fj,i);
          fine(k,gj,i)=0.7*(coarse(ck,cj,ci)+correction)-0.05*second
                       +0.475*fine(k,fj,i)-0.125*fine(k,inner,i);
        } else if (NRFLDFaceReconstruction::FengQIFLambdaTrial()) {
          const Real f1=NRFLDFaceReconstruction::FengQIFLambdaFine(
              fine,pmb,face,k,fj,i,1);
          const Real f2=NRFLDFaceReconstruction::FengQIFLambdaFine(
              fine,pmb,face,k,fj,i,2);
          fine(k,gj,i)=8.0/15.0*coarse(ck,cj,ci)+2.0/3.0*f1-0.2*f2;
        } else if (NRFLDFaceReconstruction::FengQIFPiTrial()) {
          const int inner=fj-nb.ni.ox2;
          const Real offset=NRFLDFaceReconstruction::FengQIFPiCoarseOffset(
              coarse,pmb,face,k,fj,i);
          fine(k,gj,i)=8.0/15.0*(coarse(ck,cj,ci)+offset)
                       +2.0/3.0*fine(k,fj,i)-0.2*fine(k,inner,i);
        } else if (NRFLDFaceReconstruction::QuadraticNormalTrial()) {
          const int inner=fj-nb.ni.ox2;
          if (NRFLDFaceReconstruction::UseQuadraticNormalAtFace(
                  base_fine,base_coarse,pmb,face,k,fj,i)) {
            fine(k,gj,i)=0.75*fine(k,fj,i)+0.5*(coarse(ck,cj,ci)+correction)
                         -0.25*fine(k,inner,i);
          } else {
            const Real safe_offset=NRFLDFaceReconstruction::PositiveTangentialOffset(
                fine,base_fine,base_coarse,pmb,face,k,fj,i);
            fine(k,gj,i)=(fine(k,fj,i)+2.0*(coarse(ck,cj,ci)+safe_offset))/3.0;
          }
        } else {
          fine(k,gj,i)=(fine(k,fj,i)+2.0*(coarse(ck,cj,ci)+correction))/3.0;
        }
      }
  } else {
    const int fk = nb.ni.ox3 < 0 ? pmb->ks : pmb->ke;
    const int gk = fk + nb.ni.ox3;
    const int ck = nb.ni.ox3 < 0 ? pmb->cks-1 : pmb->cke+1;
    for (int j=pmb->js; j<=pmb->je; ++j)
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        const int cj=pmb->cjs+(j-pmb->js)/2;
        const int ci=pmb->cis+(i-pmb->is)/2;
        const int face=nb.ni.ox3<0 ? 4 : 5;
        const Real correction=NRFLDPrototype::TangentialReconstruction()
            ? ((NRFLDFaceReconstruction::CoarseTangentTrial()
                 || NRFLDFaceReconstruction::CubicNormalTrial()
                 || NRFLDFaceReconstruction::DirectFaceTrial())
               ? NRFLDFaceReconstruction::CoarseTangentialOffset(
                   coarse,pmb,face,fk,j,i)
               : NRFLDFaceReconstruction::PositiveTangentialOffset(
                   fine,base_fine,base_coarse,pmb,face,fk,j,i)) : 0.0;
        if (NRFLDFaceReconstruction::DirectFaceTrial()) {
          const int inner=fk-nb.ni.ox3;
          const Real second=NRFLDFaceReconstruction::CubicSecondCoarseValue(
              coarse,pmb,face,fk,j,i);
          fine(gk,j,i)=23.0/30.0*(coarse(ck,cj,ci)+correction)
                       -1.0/15.0*second+23.0/60.0*fine(fk,j,i)
                       -1.0/12.0*fine(inner,j,i);
        } else if (NRFLDFaceReconstruction::CubicNormalTrial()) {
          const int inner=fk-nb.ni.ox3;
          const Real second=NRFLDFaceReconstruction::CubicSecondCoarseValue(
              coarse,pmb,face,fk,j,i);
          fine(gk,j,i)=0.7*(coarse(ck,cj,ci)+correction)-0.05*second
                       +0.475*fine(fk,j,i)-0.125*fine(inner,j,i);
        } else if (NRFLDFaceReconstruction::FengQIFLambdaTrial()) {
          const Real f1=NRFLDFaceReconstruction::FengQIFLambdaFine(
              fine,pmb,face,fk,j,i,1);
          const Real f2=NRFLDFaceReconstruction::FengQIFLambdaFine(
              fine,pmb,face,fk,j,i,2);
          fine(gk,j,i)=8.0/15.0*coarse(ck,cj,ci)+2.0/3.0*f1-0.2*f2;
        } else if (NRFLDFaceReconstruction::FengQIFPiTrial()) {
          const int inner=fk-nb.ni.ox3;
          const Real offset=NRFLDFaceReconstruction::FengQIFPiCoarseOffset(
              coarse,pmb,face,fk,j,i);
          fine(gk,j,i)=8.0/15.0*(coarse(ck,cj,ci)+offset)
                       +2.0/3.0*fine(fk,j,i)-0.2*fine(inner,j,i);
        } else if (NRFLDFaceReconstruction::QuadraticNormalTrial()) {
          const int inner=fk-nb.ni.ox3;
          if (NRFLDFaceReconstruction::UseQuadraticNormalAtFace(
                  base_fine,base_coarse,pmb,face,fk,j,i)) {
            fine(gk,j,i)=0.75*fine(fk,j,i)+0.5*(coarse(ck,cj,ci)+correction)
                         -0.25*fine(inner,j,i);
          } else {
            const Real safe_offset=NRFLDFaceReconstruction::PositiveTangentialOffset(
                fine,base_fine,base_coarse,pmb,face,fk,j,i);
            fine(gk,j,i)=(fine(fk,j,i)+2.0*(coarse(ck,cj,ci)+safe_offset))/3.0;
          }
        } else {
          fine(gk,j,i)=(fine(fk,j,i)+2.0*(coarse(ck,cj,ci)+correction))/3.0;
        }
      }
  }
}

//----------------------------------------------------------------------------------------
//! \brief Prolongate ghost cells

void BoundaryValues::ProlongateGhostCells(const NeighborBlock& nb,
                                          int si, int ei, int sj, int ej,
                                          int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  MeshRefinement *pmr = pmb->pmr;

  // prolongate cell-centered S/AMR-enrolled quantities (hydro, radiation, scalars, ...)
  //(unique to Hydro, PassiveScalars): swap ptrs to (w, coarse_prim) from (u, coarse_cons)
  pmr->SetHydroRefinement(HydroBoundaryQuantity::prim);
  // (r, coarse_r) from (s, coarse_s)
  if (NSCALARS > 0) {
    PassiveScalars *ps = pmb->pscalars;
    pmr->pvars_cc_[ps->refinement_idx] = std::make_tuple(&ps->r, &ps->coarse_r_);
  }

  for (auto cc_pair : pmr->pvars_cc_) {
    AthenaArray<Real> *var_cc = std::get<0>(cc_pair);
    AthenaArray<Real> *coarse_cc = std::get<1>(cc_pair);
    int nu = var_cc->GetDim4() - 1;
    pmr->ProlongateCellCenteredValues(*coarse_cc, *var_cc, 0, nu,
                                      si, ei, sj, ej, sk, ek);
    if (NRFLDPrototype::Enabled()
        && pmb->pnr != nullptr
        && (var_cc == &pmb->pnr->u_ || var_cc == &pmb->pnr->delta_u_))
      ApplyNRFLDTwoPointGhost(nb, *var_cc, *coarse_cc);
  }

  // do radiation quantities separately
  if ((NR_RADIATION_ENABLED|| IM_RADIATION_ENABLED)) {
    NRRadiation *pnrrad=pmb->pnrrad;
    AthenaArray<Real> *var_cc = pnrrad->rad_bvar.var_cc;
    AthenaArray<Real> *coarse_cc = pnrrad->rad_bvar.coarse_buf;
    int nu= var_cc->GetDim1() - 1;
    pmr->ProlongateCellCenteredValues(*coarse_cc, *var_cc, -1, 0, nu,
                                      si, ei, sj, ej, sk, ek);
  }

  // swap back MeshRefinement ptrs to standard/coarse conserved variable arrays:
  pmr->SetHydroRefinement(HydroBoundaryQuantity::cons);
  if (NSCALARS > 0) {
    PassiveScalars *ps = pmb->pscalars;
    pmr->pvars_cc_[ps->refinement_idx] = std::make_tuple(&ps->s, &ps->coarse_s_);
  }

  // prolongate face-centered S/AMR-enrolled quantities (magnetic fields)
  const int& mylevel = pmb->loc.level;
  int il, iu, jl, ju, kl, ku;
  il = si, iu = ei + 1;
  if ((nb.ni.ox1 >= 0) && (nblevel[nb.ni.ox3+1][nb.ni.ox2+1][nb.ni.ox1  ] >= mylevel))
    il++;
  if ((nb.ni.ox1 <= 0) && (nblevel[nb.ni.ox3+1][nb.ni.ox2+1][nb.ni.ox1+2] >= mylevel))
    iu--;
  if (pmb->block_size.nx2 > 1) {
    jl = sj, ju = ej + 1;
    if ((nb.ni.ox2 >= 0) && (nblevel[nb.ni.ox3+1][nb.ni.ox2  ][nb.ni.ox1+1] >= mylevel))
      jl++;
    if ((nb.ni.ox2 <= 0) && (nblevel[nb.ni.ox3+1][nb.ni.ox2+2][nb.ni.ox1+1] >= mylevel))
      ju--;
  } else {
    jl = sj;
    ju = ej;
  }
  if (pmb->block_size.nx3 > 1) {
    kl = sk, ku = ek + 1;
    if ((nb.ni.ox3 >= 0) && (nblevel[nb.ni.ox3  ][nb.ni.ox2+1][nb.ni.ox1+1] >= mylevel))
      kl++;
    if ((nb.ni.ox3 <= 0) && (nblevel[nb.ni.ox3+2][nb.ni.ox2+1][nb.ni.ox1+1] >= mylevel))
      ku--;
  } else {
    kl = sk;
    ku = ek;
  }
  for (auto fc_pair : pmr->pvars_fc_) {
    FaceField *var_fc = std::get<0>(fc_pair);
    FaceField *coarse_fc = std::get<1>(fc_pair);

    // step 1. calculate x1 outer surface fields and slopes
    pmr->ProlongateSharedFieldX1((*coarse_fc).x1f, (*var_fc).x1f, il, iu, sj, ej, sk, ek);
    // step 2. calculate x2 outer surface fields and slopes
    pmr->ProlongateSharedFieldX2((*coarse_fc).x2f, (*var_fc).x2f, si, ei, jl, ju, sk, ek);
    // step 3. calculate x3 outer surface fields and slopes
    pmr->ProlongateSharedFieldX3((*coarse_fc).x3f, (*var_fc).x3f, si, ei, sj, ej, kl, ku);

    // step 4. calculate the internal finer fields using the Toth & Roe method
    pmr->ProlongateInternalField((*var_fc), si, ei, sj, ej, sk, ek);
  }

  // now that the ghost-ghost zones are filled and prolongated,
  // calculate the loop limits for the finer grid
  int fsi, fei, fsj, fej, fsk, fek;
  fsi = (si - pmb->cis)*2 + pmb->is;
  fei = (ei - pmb->cis)*2 + pmb->is + 1;
  if (pmb->block_size.nx2 > 1) {
    fsj = (sj - pmb->cjs)*2 + pmb->js;
    fej = (ej - pmb->cjs)*2 + pmb->js + 1;
  } else {
    fsj = pmb->js;
    fej = pmb->je;
  }
  if (pmb->block_size.nx3 > 1) {
    fsk = (sk - pmb->cks)*2 + pmb->ks;
    fek = (ek - pmb->cks)*2 + pmb->ks + 1;
  } else {
    fsk = pmb->ks;
    fek = pmb->ke;
  }

  // temporarily hardcode Hydro and Field array access
  Hydro *ph = pmb->phydro;
  Field *pf = nullptr;

  // KGF: COUPLING OF QUANTITIES (must be manually specified)
  // Field prolongation completed, calculate cell centered fields
  if (MAGNETIC_FIELDS_ENABLED) {
    pf = pmb->pfield;
    pf->CalculateCellCenteredField(pf->b, pf->bcc, pmb->pcoord,
                                   fsi, fei, fsj, fej, fsk, fek);
  }
  //! \note (felker):
  //! - passing nullptrs (pf) if no MHD (coarse_* no longer in MeshRefinement)
  //!   (may be fine to unconditionally directly set to pmb->pfield now.
  //!    see comment in ApplyPhysicalBoundariesOnCoarseLevel()

  // KGF: COUPLING OF QUANTITIES (must be manually specified)
  // calculate conservative variables
  pmb->peos->PrimitiveToConserved(ph->w, pf->bcc, ph->u, pmb->pcoord,
                                  fsi, fei, fsj, fej, fsk, fek);
  if (NSCALARS > 0) {
    PassiveScalars *ps = pmb->pscalars;
    pmb->peos->PassiveScalarPrimitiveToConserved(ps->r, ph->u, ps->s, pmb->pcoord,
                                                 fsi, fei, fsj, fej, fsk, fek);
  }
  return;
}


//----------------------------------------------------------------------------------------
//! \fn void BoundaryValues::ProlongateFLDGhostCells(const NeighborBlock& nb,
//!                                               int si, int ei, int sj, int ej,
//!                                               int sk, int ek)
//! \brief Prolongate ghost cells for FLD advection

void BoundaryValues::ProlongateFLDGhostCells(const NeighborBlock& nb,
                                          int si, int ei, int sj, int ej,
                                          int sk, int ek) {
  MeshBlock *pmb = pmy_block_;
  MeshRefinement *pmr = pmb->pmr;

  if (NRMGFLD_ENABLED) {
    FLD *prfld = pmb->prfld;
    pmr->pvars_cc_[prfld->refinement_idx] = std::make_tuple(&prfld->u_rad, &prfld->coarse_u_rad);
  }

  // for (auto cc_pair : pmr->pvars_cc_) {
    auto cc_pair = pmr->pvars_cc_[pmb->prfld->refinement_idx];
    AthenaArray<Real> *var_cc = std::get<0>(cc_pair);
    AthenaArray<Real> *coarse_cc = std::get<1>(cc_pair);
    int nu = var_cc->GetDim4() - 1;
    pmr->ProlongateCellCenteredValues(*coarse_cc, *var_cc, 0, nu,
                                      si, ei, sj, ej, sk, ek);
  // }

  if (NRMGFLD_ENABLED) {
    FLD *prfld = pmb->prfld;
    pmr->pvars_cc_[prfld->refinement_idx] = std::make_tuple(&prfld->u_rad, &prfld->coarse_u_rad);
  }
  return;
}
