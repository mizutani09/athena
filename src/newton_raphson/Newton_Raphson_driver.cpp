//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file Newton_Raphson_driver.cpp
//! \brief implementation of functions in class NewtonRaphsonDriver

// C headers

// C++ headers
#include <algorithm>
#include <cmath>
#include <cstdlib>    // abs
#include <limits>
#include <iomanip>    // setprecision
#include <iostream>   // endl
#include <sstream>    // sstream
#include <stdexcept>  // runtime_error
#include <string>     // c_str()

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/cc/nr/bvals_nr.hpp"
#include "../coordinates/coordinates.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"
#include "Newton_Raphson.hpp"
#include "../linear_solver/schur_linear_solver_driver.hpp"
#include "../linear_solver/linear_solver.hpp"
#include "../task_list/nr_task_list.hpp"
#include "../utils/nrfld_prototype_flags.hpp"

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

#ifdef OPENMP_PARALLEL
#include <omp.h>
#endif

const char *NewtonSolveReasonName(NewtonSolveReason reason) {
  switch (reason) {
    case NewtonSolveReason::converged: return "converged";
    case NewtonSolveReason::accepted_backward_retry: return "accepted_backward_retry";
    case NewtonSolveReason::backward_retry_gate_failed: return "backward_retry_gate_failed";
    case NewtonSolveReason::accepted_relaxed: return "accepted_relaxed";
    case NewtonSolveReason::fixed_iterations_complete:
      return "fixed_iterations_complete";
    case NewtonSolveReason::dt_zero_initialization:
      return "dt_zero_initialization";
    case NewtonSolveReason::initial_nonfinite: return "initial_nonfinite";
    case NewtonSolveReason::final_nonfinite: return "final_nonfinite";
    case NewtonSolveReason::operator_retry_requested:
      return "operator_retry_requested";
    case NewtonSolveReason::stagnation: return "stagnation";
    case NewtonSolveReason::backtracking_exhausted:
      return "backtracking_exhausted";
    case NewtonSolveReason::max_iterations: return "max_iterations";
  }
  return "unknown";
}

namespace {

void PrintMaxDefectStencil(NewtonRaphson *pnr, int k, int j, int i, Real signed_defect) {
  MeshBlock *pmb = pnr->pmy_block_;
  const int is = pmb->is;
  const int ie = pmb->ie;
  const int js = pmb->js;
  const int je = pmb->je;
  const int ks = pmb->ks;
  const int ke = pmb->ke;
  const Real dx = pmb->pcoord->dx1f(i);
  const Real idx2 = 1.0/(dx*dx);

  auto print_axis_triplet = [&](const char *label, int km, int jm, int im,
                                int kc, int jc, int ic,
                                int kp, int jp, int ip) {
    std::cout << "      " << label
              << " u=(" << pnr->u_(km, jm, im) << ", "
              << pnr->u_(kc, jc, ic) << ", "
              << pnr->u_(kp, jp, ip) << ")"
              << " def=(" << pnr->def_(0, km, jm, im) << ", "
              << pnr->def_(0, kc, jc, ic) << ", "
              << pnr->def_(0, kp, jp, ip) << ")"
              << std::endl;
  };

  std::cout << "      max_defect_stencil rank=" << Globals::my_rank
            << " gid=" << pmb->gid
            << " signed_def=" << signed_defect
            << " level=" << pmb->loc.level
            << " logical_loc=(" << pmb->loc.lx1 << ","
            << pmb->loc.lx2 << "," << pmb->loc.lx3 << ")"
            << " block_i=[" << is << "," << ie << "]"
            << " block_j=[" << js << "," << je << "]"
            << " block_k=[" << ks << "," << ke << "]"
            << " on_edge=(" << (i == is || i == ie)
            << "," << (j == js || j == je)
            << "," << (k == ks || k == ke) << ")"
            << std::endl;

  std::cout << "      face_neighbor_levels"
            << " xm=" << pmb->pbval->nblevel[1][1][0]
            << " xp=" << pmb->pbval->nblevel[1][1][2]
            << " ym=" << pmb->pbval->nblevel[1][0][1]
            << " yp=" << pmb->pbval->nblevel[1][2][1]
            << " zm=" << pmb->pbval->nblevel[0][1][1]
            << " zp=" << pmb->pbval->nblevel[2][1][1]
            << std::endl;

  print_axis_triplet("x-neigh", k, j, i - 1, k, j, i, k, j, i + 1);
  print_axis_triplet("y-neigh", k, j - 1, i, k, j, i, k, j + 1, i);
  print_axis_triplet("z-neigh", k - 1, j, i, k, j, i, k + 1, j, i);

  const Real diff_xm = -pnr->coeff_(linearSolver::DXMF, k, j, i)
      * (pnr->u_(k, j, i - 1) - pnr->u_(k, j, i)) * idx2;
  const Real diff_xp = -pnr->coeff_(linearSolver::DXPF, k, j, i)
      * (pnr->u_(k, j, i + 1) - pnr->u_(k, j, i)) * idx2;
  const Real diff_ym = -pnr->coeff_(linearSolver::DYMF, k, j, i)
      * (pnr->u_(k, j - 1, i) - pnr->u_(k, j, i)) * idx2;
  const Real diff_yp = -pnr->coeff_(linearSolver::DYPF, k, j, i)
      * (pnr->u_(k, j + 1, i) - pnr->u_(k, j, i)) * idx2;
  const Real diff_zm = -pnr->coeff_(linearSolver::DZMF, k, j, i)
      * (pnr->u_(k - 1, j, i) - pnr->u_(k, j, i)) * idx2;
  const Real diff_zp = -pnr->coeff_(linearSolver::DZPF, k, j, i)
      * (pnr->u_(k + 1, j, i) - pnr->u_(k, j, i)) * idx2;
  const Real diff_sum = diff_xm + diff_xp + diff_ym + diff_yp + diff_zm + diff_zp;
  std::cout << "      diff_contrib"
            << " xm=" << diff_xm
            << " xp=" << diff_xp
            << " ym=" << diff_ym
            << " yp=" << diff_yp
            << " zm=" << diff_zm
            << " zp=" << diff_zp
            << " sum=" << diff_sum
            << std::endl;

  std::cout << "      coeff center DCCF=" << pnr->coeff_(linearSolver::DCCF, k, j, i)
            << " DCCS=" << pnr->coeff_(linearSolver::DCCS, k, j, i)
            << " DXMF=" << pnr->coeff_(linearSolver::DXMF, k, j, i)
            << " DXPF=" << pnr->coeff_(linearSolver::DXPF, k, j, i)
            << " DYMF=" << pnr->coeff_(linearSolver::DYMF, k, j, i)
            << " DYPF=" << pnr->coeff_(linearSolver::DYPF, k, j, i)
            << " DZMF=" << pnr->coeff_(linearSolver::DZMF, k, j, i)
            << " DZPF=" << pnr->coeff_(linearSolver::DZPF, k, j, i)
            << std::endl;
  std::cout << "      src center=" << pnr->src_(k, j, i)
            << " uold center=" << pnr->uold_(k, j, i)
            << " u center=" << pnr->u_(k, j, i)
            << " x=(" << pmb->pcoord->x1v(i) << ","
            << pmb->pcoord->x2v(j) << ","
            << pmb->pcoord->x3v(k) << ")"
            << std::endl;
  pnr->PrintCellPhysicsDebug(k, j, i);
}

}  // namespace

// constructor, initializes data structures and parameters

NewtonRaphsonDriver::NewtonRaphsonDriver(Mesh *pm,
                 int invar, int ncoeff, int nmatrix,
                 bool allow_low_dimension) :
    nranks_(Globals::nranks),
    nthreads_(pm->num_mesh_threads_),
    nbtotal_(pm->nbtotal),
    nvar_(invar), ncoeff_(ncoeff), nmatrix_(nmatrix),
    // matrixmode_(0), // 0: fixed, 1: update after every V-cycle
    // nrbx1_(pm->nrbx1), nrbx2_(pm->nrbx2), nrbx3_(pm->nrbx3),
    pmy_mesh_(pm),
    needinit_(true), fshowdef_(false), use_correction_smoothing_fallback_(false),
    abort_on_failure_(true), full_solve_retry_requested_(false),
    diagnostic_verbosity_(0),
    eps_(-1.0), relaxed_l2_eps_(-1.0), relaxed_max_eps_(-1.0), dt_(0.0),
    step_scale_(1.0),
    backtrack_factor_(0.5), min_step_scale_(0.05), niter_(-1),
    nr_max_iterations_(100), max_backtrack_(0)
    // nb_rank_(0)
    {
  std::cout << std::scientific << std::setprecision(15);

  if (!allow_low_dimension &&
      (pmy_mesh_->mesh_size.nx2==1 || pmy_mesh_->mesh_size.nx3==1)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in NewtonRaphsonDriver::NewtonRaphsonDriver" << std::endl
        << "Currently the Newton-Raphson solver works only in 3D." << std::endl;
    ATHENA_ERROR(msg);
    return;
  }
  if ( !(pmy_mesh_->use_uniform_meshgen_fn_[X1DIR])
    || !(pmy_mesh_->use_uniform_meshgen_fn_[X2DIR])
    || !(pmy_mesh_->use_uniform_meshgen_fn_[X3DIR])) {
    std::stringstream msg;
    msg << "### FATAL ERROR in NewtonRaphsonDriver::NewtonRaphsonDriver" << std::endl
        << "Non-uniform mesh spacing is not supported." << std::endl;
    ATHENA_ERROR(msg);
    return;
  }

  // NRBoundaryFunction_[BoundaryFace::inner_x1] = pmy_mesh_->NRBoundaryFunc_[BoundaryFace::inner_x1];
  for (int i = 0; i < 6; ++i) {
    nr_mesh_bcs_[i] = pmy_mesh_->mesh_bcs[i];
    NRBoundaryFunction_[i] = pmy_mesh_->NRBoundaryFunc_[i];
  }

  // ranklist_  = new int[nbtotal_];
  // int nv = std::max(nvar_*2, ncoeff_);
  // rootbuf_ = new Real[nbtotal_*nv];
  // for (int n = 0; n < nbtotal_; ++n)
  //   ranklist_[n] = pmy_mesh_->ranklist[n];
  // nslist_  = new int[nranks_];
  // nblist_  = new int[nranks_];
  // nvlist_  = new int[nranks_];
  // nvslist_ = new int[nranks_];
  // nvlisti_  = new int[nranks_];
  // nvslisti_ = new int[nranks_];
  // if (ncoeff_ > 0) {
  //   nclist_  = new int[nranks_];
  //   ncslist_ = new int[nranks_];
  // }


#ifdef MPI_PARALLEL
  MPI_Comm_dup(MPI_COMM_WORLD, &MPI_COMM_NEWTON_RAPHSON);
  nr_phys_id_ = pmy_mesh_->ReserveTagPhysIDs(1);
#endif
  nrtlist_coeff_ = new NewtonRaphsonTaskList(this, NewtonRaphsonTaskList::Mode::coeff);
  nrtlist_post_ = new NewtonRaphsonTaskList(this, NewtonRaphsonTaskList::Mode::post);

//   if (maxreflevel_ > 0) { // SMR / AMR
//     octets_ = new std::vector<MGOctet>[maxreflevel_];
//     octetmap_ = new std::unordered_map<LogicalLocation, int,
//                                        LogicalLocationHash>[maxreflevel_];
//     octetbflag_ = new std::vector<bool>[maxreflevel_];
//     noctets_ = new int[maxreflevel_]();
//     pmaxnoct_ = new int[maxreflevel_]();

//     int nth = 1;
// #ifdef OPENMP_PARALLEL
//     nth = omp_get_max_threads();
// #endif
//     cbuf_ = new AthenaArray<Real>[nth];
//     cbufold_ = new AthenaArray<Real>[nth];
//     ncoarse_ = new AthenaArray<bool>[nth];
//     nv = std::max(nvar_, ncoeff_);
//     for (int n = 0; n < nth; ++n) {
//       cbuf_[n].NewAthenaArray(nv,3,3,3);
//       cbufold_[n].NewAthenaArray(nv,3,3,3);
//       ncoarse_[n].NewAthenaArray(3,3,3);
//     }
//   }

  // if (NRMGFLD_ENABLED) {
  //   pschur_driver_ = new SchurLinearSolverDriver(pm, pin);
  // } else {
  //   std::stringstream msg;
  //   msg << "### FATAL ERROR in NewtonRaphsonDriver::NewtonRaphsonDriver" << std::endl
  //       << "Failed to allocate linear solver" << std::endl;
  //   ATHENA_ERROR(msg);
  // }
}

//! destructor

NewtonRaphsonDriver::~NewtonRaphsonDriver() {
  // delete [] ranklist_;
  // delete [] nslist_;
  // delete [] nblist_;
  // delete [] nvlist_;
  // delete [] nvslist_;
  // delete [] nvlisti_;
  // delete [] nvslisti_;
  // delete [] rootbuf_;
  // if (ncoeff_ > 0) {
  //   delete [] nclist_;
  //   delete [] ncslist_;
  // }
#ifdef MPI_PARALLEL
  MPI_Comm_free(&MPI_COMM_NEWTON_RAPHSON);
#endif
  delete nrtlist_coeff_;
  delete nrtlist_post_;
}


//----------------------------------------------------------------------------------------
//! \fn void NewtonRaphsonDriver::CheckBoundaryFunctions()
//  \brief check boundary functions and set some internal flags.

void NewtonRaphsonDriver::CheckBoundaryFunctions() {
  switch(nr_mesh_bcs_[BoundaryFace::inner_x1]) {
    case BoundaryFlag::user:
      if (NRBoundaryFunction_[BoundaryFace::inner_x1] == nullptr) {
        std::stringstream msg;
        msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
            << "A user-defined boundary condition is specified for " << std::endl
            << "inner_x1 but no function is enrolled." << std::endl;
        ATHENA_ERROR(msg);
      }
      break;
    case BoundaryFlag::periodic:
    case BoundaryFlag::outflow:
      break;
    default:
      std::stringstream msg;
      msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
          << "Invalid or no boundary type is specified." << std::endl;
      ATHENA_ERROR(msg);
      break;
  }
  switch(nr_mesh_bcs_[BoundaryFace::outer_x1]) {
    case BoundaryFlag::user:
      if (NRBoundaryFunction_[BoundaryFace::outer_x1] == nullptr) {
        std::stringstream msg;
        msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
            << "A user-defined boundary condition is specified for " << std::endl
            << "outer_x1 but no function is enrolled." << std::endl;
        ATHENA_ERROR(msg);
      }
      break;
    case BoundaryFlag::periodic:
    case BoundaryFlag::outflow:
      break;
    default:
      std::stringstream msg;
      msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
          << "Invalid or no boundary type is specified." << std::endl;
      ATHENA_ERROR(msg);
      break;
  }
  switch(nr_mesh_bcs_[BoundaryFace::inner_x2]) {
    case BoundaryFlag::user:
      if (NRBoundaryFunction_[BoundaryFace::inner_x2] == nullptr) {
        std::stringstream msg;
        msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
            << "A user-defined boundary condition is specified for " << std::endl
            << "inner_x2 but no function is enrolled." << std::endl;
        ATHENA_ERROR(msg);
      }
      break;
    case BoundaryFlag::periodic:
    case BoundaryFlag::outflow:
      break;
    default:
      std::stringstream msg;
      msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
          << "Invalid or no boundary type is specified." << std::endl;
      ATHENA_ERROR(msg);
      break;
  }
  switch(nr_mesh_bcs_[BoundaryFace::outer_x2]) {
    case BoundaryFlag::user:
      if (NRBoundaryFunction_[BoundaryFace::outer_x2] == nullptr) {
        std::stringstream msg;
        msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
            << "A user-defined boundary condition is specified for " << std::endl
            << "outer_x2 but no function is enrolled." << std::endl;
        ATHENA_ERROR(msg);
      }
      break;
    case BoundaryFlag::periodic:
    case BoundaryFlag::outflow:
      break;
    default:
      std::stringstream msg;
      msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
          << "Invalid or no boundary type is specified." << std::endl;
      ATHENA_ERROR(msg);
      break;
  }
  switch(nr_mesh_bcs_[BoundaryFace::inner_x3]) {
    case BoundaryFlag::user:
      if (NRBoundaryFunction_[BoundaryFace::inner_x3] == nullptr) {
        std::stringstream msg;
        msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
            << "A user-defined boundary condition is specified for " << std::endl
            << "inner_x3 but no function is enrolled." << std::endl;
        ATHENA_ERROR(msg);
      }
      break;
    case BoundaryFlag::periodic:
    case BoundaryFlag::outflow:
      break;
    default:
      std::stringstream msg;
      msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
          << "Invalid or no boundary type is specified." << std::endl;
      ATHENA_ERROR(msg);
      break;
  }
  switch(nr_mesh_bcs_[BoundaryFace::outer_x3]) {
    case BoundaryFlag::user:
      if (NRBoundaryFunction_[BoundaryFace::outer_x3] == nullptr) {
        std::stringstream msg;
        msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
            << "A user-defined boundary condition is specified for " << std::endl
            << "outer_x3 but no function is enrolled." << std::endl;
        ATHENA_ERROR(msg);
      }
      break;
    case BoundaryFlag::periodic:
    case BoundaryFlag::outflow:
      break;
    default:
      std::stringstream msg;
      msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
          << "Invalid or no boundary type is specified." << std::endl;
      ATHENA_ERROR(msg);
      break;
  }

  // check periodic boundary conditions
  for (int i = 0; i < 6; ++i) {
    if (pmy_mesh_->mesh_bcs[i] == BoundaryFlag::periodic
     || nr_mesh_bcs_[i] == BoundaryFlag::periodic) {
      if (pmy_mesh_->mesh_bcs[i] != nr_mesh_bcs_[i]) {
        std::stringstream msg;
        msg << "### FATAL ERROR in NewtonRaphsonDriver::CheckBoundaryFunctions" << std::endl
            << "When periodic boundary condition is set either for" << std::endl
            << "Multigrid or for the main part, both must be periodic." << std::endl;
        ATHENA_ERROR(msg);
      }
    }
  }

  return;
}


NewtonSolveResult NewtonRaphsonDriver::Solve_general(int stage, Real dt) {
  const bool retry_enabled = dt > 0.0
      && NRFLDPrototype::Flag("ATHENA_NRFLD_TANGENTIAL_FULL_SOLVE_RETRY")
      && NRFLDPrototype::TangentialReconstruction();
  auto retry_without_tangential = [&](const char *primary_reason,
                                      int primary_iterations) {
    if (Globals::my_rank == 0) {
      std::cout << "[NR_TANGENTIAL_FULL_RETRY] cycle=" << pmy_mesh_->ncycle
                << " stage=" << stage << " dt=" << dt
                << " primary_reason=" << primary_reason
                << " primary_iterations=" << primary_iterations
                << " action=restart_without_tangential_reconstruction"
                << std::endl;
    }
    NRFLDPrototype::SetTangentialOverride(0);
    NewtonSolveResult retry;
    try {
      retry = Solve_general_once(stage, dt);
    } catch (...) {
      NRFLDPrototype::SetTangentialOverride(-1);
      throw;
    }
    // A successful recovery establishes that the tangential form is unsafe for
    // this trajectory and expensive even when it converges.  Retain the robust
    // two-point form until process exit.  If recovery itself fails, restore the
    // configured mode so the caller receives a failure without hidden state.
    if (!retry.IsSuccess()) NRFLDPrototype::SetTangentialOverride(-1);
    if (Globals::my_rank == 0) {
      std::cout << "[NR_TANGENTIAL_FULL_RETRY] cycle=" << pmy_mesh_->ncycle
                << " stage=" << stage
                << " retry_status=" << NewtonSolveReasonName(retry.reason)
                << " retry_iterations=" << retry.iterations
                << " committed=" << retry.committed
                << " two_point_latched=" << retry.IsSuccess() << std::endl;
    }
    return retry;
  };

  const auto solve_with_operator_retry = [&]() {
    NewtonSolveResult result;
    try {
      result = Solve_general_once(stage, dt);
    } catch (const std::runtime_error &error) {
      const bool fgmres_failure = std::string(error.what()).find(
          "linearMGDriver::SolveFGMRES") != std::string::npos;
      if (!retry_enabled || !fgmres_failure) throw;
      return retry_without_tangential("fgmres_failure", -1);
    }
    if (!retry_enabled || result.IsSuccess()
        || result.reason == NewtonSolveReason::initial_nonfinite
        || result.reason == NewtonSolveReason::final_nonfinite)
      return result;
    return retry_without_tangential(NewtonSolveReasonName(result.reason),
                                    result.iterations);
  };
  backward_retry_requested_ = false;
  NewtonSolveResult result = solve_with_operator_retry();
  if (!backward_retry_enabled_ || result.IsSuccess() || dt <= 0.0
      || result.reason == NewtonSolveReason::initial_nonfinite
      || result.reason == NewtonSolveReason::final_nonfinite
      || result.reason == NewtonSolveReason::operator_retry_requested)
    return result;
  const Real retry_target = (eps_ == 0.0)
      ? 64.0*std::numeric_limits<Real>::epsilon() : eps_;
  const bool gas_dominated_failure =
      (result.reason == NewtonSolveReason::backtracking_exhausted
       || result.reason == NewtonSolveReason::stagnation
       || result.reason == NewtonSolveReason::max_iterations)
      && std::isfinite(result.final_gas_max_norm)
      && std::isfinite(result.final_total_energy_max_norm)
      && result.final_gas_max_norm > retry_target
      && result.final_total_energy_max_norm <= retry_target
      && result.final_gas_max_norm >= 100.0*result.final_total_energy_max_norm;
  if (!backward_retry_requested_ && !gas_dominated_failure) return result;
  const bool preempted_ordinary_solve = backward_retry_requested_;
  if (Globals::my_rank == 0)
    std::cout << "[NR_BACKWARD_RETRY] cycle=" << pmy_mesh_->ncycle
              << " stage=" << stage << " trigger="
              << (gas_dominated_failure ? "gas_dominated_failure" : "stagnation")
              << " primary_status=" << NewtonSolveReasonName(result.reason)
              << " action=restart_from_old_state" << std::endl;
  backward_retry_active_ = true;
  SetBackwardErrorRetryMode(true);
  try {
    result = solve_with_operator_retry();
  } catch (...) {
    SetBackwardErrorRetryMode(false);
    backward_retry_active_ = false;
    throw;
  }
  SetBackwardErrorRetryMode(false);
  backward_retry_active_ = false;
  if (!result.IsSuccess() && preempted_ordinary_solve) {
    if (Globals::my_rank == 0)
      std::cout << "[NR_BACKWARD_RETRY] retry_status="
                << NewtonSolveReasonName(result.reason)
                << " action=resume_ordinary_full_solve" << std::endl;
    // The early stagnation trigger may have interrupted an ordinary solve
    // that would eventually pass. Re-run it without early detection before
    // reporting a failure; no implicit state was committed by either attempt.
    backward_retry_enabled_ = false;
    try {
      result = solve_with_operator_retry();
    } catch (...) {
      backward_retry_enabled_ = true;
      throw;
    }
    backward_retry_enabled_ = true;
  }
  if (result.reason == NewtonSolveReason::accepted_backward_retry
      && Globals::my_rank == 0)
    std::cout << "### WARNING: NR-FLD accepted a backward-error retry after "
              << "the standard Newton solve stalled; inspect "
              << "[NR_BACKWARD_RETRY_GATE] and conservation diagnostics."
              << std::endl;
  return result;
}

NewtonSolveResult NewtonRaphsonDriver::Solve_general_once(int stage, Real dt) {
  // std::cout << "In NewtonRaphsonDriver::Solve_general" << std::endl;
  stage_ = stage;
  dt_ = dt;
  NewtonSolveResult result;
  full_solve_retry_requested_ = false;
  const bool fixed_mode = (eps_ <= 0.0 && niter_ >= 0);
  const bool initialization_step = (pmy_mesh_->ncycle == 0 && dt_ == 0.0);
  // Construct the NewtonRaphson array
  vnr_.clear();
  for (int i = 0; i < pmy_mesh_->nblocal; ++i)
    vnr_.push_back(pmy_mesh_->my_blocks(i)->pnr);
  pschur_driver_->BeginTimeStep();


  // data load
#pragma omp parallel for num_threads(nthreads_)
  for (int b = 0; b < static_cast<int>(vnr_.size()); ++b) {
    NewtonRaphson *pnr = vnr_[b];
    MeshBlock *pmb = pnr->pmy_block_;
    pnr->LoadVariables();
  }
  if (dt_ > 0.0 && NRFLDPrototype::Enabled()) {
    // LoadVariables copies the radiation state before Newton's own coarse/fine
    // exchange.  The prototype's interface stencil must be present even for
    // the initial residual and Jacobian, not just after the first correction.
    NewtonRaphsonTaskList initial_boundary(this, NewtonRaphsonTaskList::Mode::boundary);
    initial_boundary.DoTaskListOneStage(stage_);
  }

  // calc coefficients for initial setup
  // std::cout << "Number of NewtonRaphson objects: " << vnr_.size() << std::endl;
  const bool shared_face_coeff = NRFLDPrototype::SharedCoeff();
  if (shared_face_coeff) {
#pragma omp parallel for num_threads(nthreads_)
    for (int b = 0; b < static_cast<int>(vnr_.size()); ++b) {
      NewtonRaphson *pnr = vnr_[b];
      MeshBlock *pmb = pnr->pmy_block_;
      pnr->CalculateCoefficientsOnce(pnr->u_, pmb->phydro->w,
                                     pnr->def_coeff_, pnr->derivetive_);
    }
    SyncInterfaceFaceMoments();
#pragma omp parallel for num_threads(nthreads_)
    for (int b = 0; b < static_cast<int>(vnr_.size()); ++b) {
      NewtonRaphson *pnr = vnr_[b];
      pnr->CalculateCoefficients(pnr->uold_, pnr->u_,
          pnr->def_coeff_, pnr->coeff_, pnr->derivetive_, pnr->src_, dt_);
    }
  } else {
#pragma omp parallel for num_threads(nthreads_)
    for (int b = 0; b < static_cast<int>(vnr_.size()); ++b) {
      NewtonRaphson *pnr = vnr_[b];
      MeshBlock *pmb = pnr->pmy_block_;
      pnr->CalculateCoefficientsOnce(pnr->u_, pmb->phydro->w,
                                    pnr->def_coeff_, pnr->derivetive_);
      pnr->CalculateCoefficients(pnr->uold_, pnr->u_,
        pnr->def_coeff_, pnr->coeff_, pnr->derivetive_, pnr->src_,
        dt_);
    }
  }
  // Optional physics-specific finite-difference checks run after the initial
  // residual and Jacobian have been assembled, and must restore that state.
  RunJacobianDiagnostics();

  int n = 0;
  int slow_iterations = 0;
  NewtonResidualNorms norms;
  CalculateDefectNorms(norms);
  Real def = norms.l2_norm;
  Real defmax = norms.max_norm;
  auto store_result_norms = [&result](const NewtonResidualNorms &values,
                                      bool initial) {
    if (initial) {
      result.initial_norm = values.l2_norm;
      result.initial_max_norm = values.max_norm;
      result.initial_gas_l2_norm = values.gas_l2_norm;
      result.initial_gas_max_norm = values.gas_max_norm;
      result.initial_radiation_l2_norm = values.radiation_l2_norm;
      result.initial_radiation_max_norm = values.radiation_max_norm;
      result.initial_total_energy_l2_norm = values.total_energy_l2_norm;
      result.initial_total_energy_max_norm = values.total_energy_max_norm;
    } else {
      result.final_norm = values.l2_norm;
      result.final_max_norm = values.max_norm;
      result.final_gas_l2_norm = values.gas_l2_norm;
      result.final_gas_max_norm = values.gas_max_norm;
      result.final_radiation_l2_norm = values.radiation_l2_norm;
      result.final_radiation_max_norm = values.radiation_max_norm;
      result.final_total_energy_l2_norm = values.total_energy_l2_norm;
      result.final_total_energy_max_norm = values.total_energy_max_norm;
    }
  };
  store_result_norms(norms, true);

  // std::cout << "epsilon for Newton-Raphson: " << eps_ << std::endl;

  if (diagnostic_verbosity_ >= 1 && Globals::my_rank == 0)
    std::cout << "[NR_INITIAL] l2=" << def << " max=" << defmax
              << " gas_l2=" << norms.gas_l2_norm
              << " gas_max=" << norms.gas_max_norm
              << " radiation_l2=" << norms.radiation_l2_norm
              << " radiation_max=" << norms.radiation_max_norm
              << " total_energy_l2=" << norms.total_energy_l2_norm
              << " total_energy_max=" << norms.total_energy_max_norm << std::endl;
  if (!norms.finite) {
    result.reason = NewtonSolveReason::initial_nonfinite;
    store_result_norms(norms, false);
    if (Globals::my_rank == 0) {
      std::cout << "[NR] status=" << NewtonSolveReasonName(result.reason)
                << " iterations=0 initial_defect=" << def
                << " final_defect=" << def << std::endl;
    }
    return result;
  }
  // A zero input threshold requests automatic convergence control.  Do not
  // launch multigrid cycles for a relative defect already below floating-point
  // resolution; such cycles cannot improve the state and can instead toggle
  // stiff LTE variables between adjacent representable values.
  const Real stopping_defect = (eps_ == 0.0)
      ? 64.0*std::numeric_limits<Real>::epsilon() : eps_;
  const auto meets_stopping = [&norms, stopping_defect]() {
    // The combined L2 norm controls the nonlinear merit function.  Requiring
    // the combined max norm as well prevents a localized residual from being
    // hidden by averaging over a large mesh.
    return norms.l2_norm <= stopping_defect
        && norms.max_norm <= stopping_defect;
  };
  const bool relaxed_enabled = relaxed_l2_eps_ > 0.0 && relaxed_max_eps_ > 0.0;
  const auto meets_relaxed_stopping = [&]() {
    return relaxed_enabled && norms.finite
        && norms.l2_norm <= relaxed_l2_eps_
        && norms.max_norm <= relaxed_max_eps_;
  };
  const auto accept_relaxed = [&](NewtonSolveReason trigger) {
    if (fixed_mode || !meets_relaxed_stopping()) return false;
    result.reason = NewtonSolveReason::accepted_relaxed;
    result.relaxed_trigger = trigger;
    result.committed = true;
    if (Globals::my_rank == 0) {
      std::cout << "### WARNING in NewtonRaphsonDriver::SolveIterative" << std::endl
                << "Accepting a finite relaxed-tolerance Newton-Raphson iterate: "
                << "trigger=" << NewtonSolveReasonName(trigger)
                << ", l2=" << norms.l2_norm
                << ", max=" << norms.max_norm
                << ", target=" << stopping_defect
                << ", accept_l2=" << relaxed_l2_eps_
                << ", accept_max=" << relaxed_max_eps_
                << ", niter=" << n << "." << std::endl;
    }
    return true;
  };
  if (!fixed_mode && meets_stopping()) {
    result.reason = initialization_step ? NewtonSolveReason::dt_zero_initialization
                                        : NewtonSolveReason::converged;
    result.committed = true;
  }
  while (result.committed == false
         && (fixed_mode ? n < niter_ : !meets_stopping())) {
    // if (matrixmode_ == 1)
    //   CalculateMatrix();
    const NewtonResidualNorms old_norms = norms;
    Real olddef = def, oldmax = defmax;
    Real trial_scale = 1.0;
    bool accepted = false;
    const bool base_extended_smoothing =
        pschur_driver_->ExtendedCorrectionSmoothing();
    const Real base_coarse_corr_scale = pschur_driver_->GetCoarseCorrectionScale();
    bool use_smoothing_retry = false;
    Real coarse_corr_trial_scale = base_coarse_corr_scale;
    int nback = 0;
    int ncoarse_retry = 0;
    int trial_attempt = 0;
    bool solve_direction = true;

    while (true) {
      for (auto itr = vnr_.begin(); itr < vnr_.end(); itr++) {
        NewtonRaphson *pnr = *itr;
        pnr->StoreIterate();
      }

      step_scale_ = trial_scale;
      pschur_driver_->SetExtendedCorrectionSmoothing(
          base_extended_smoothing || use_smoothing_retry);
      pschur_driver_->SetCoarseCorrectionScale(coarse_corr_trial_scale);
      // A line search must scale one fixed Newton direction.  Re-solving the
      // linear system at every trial can return a different approximate MG
      // solution (for example when the red/black starting color changes), so
      // only expert retries that alter the linear solver request a new one.
      SolveOneCycle(solve_direction);
      if (full_solve_retry_requested_) {
        norms = old_norms;
        def = norms.l2_norm;
        defmax = norms.max_norm;
        result.reason = NewtonSolveReason::operator_retry_requested;
        break;
      }
      solve_direction = false;

      // Evaluate every line-search candidate with coefficients assembled at
      // that candidate.  FLD's flux limiter can change sharply in optically
      // thin cells, so comparing a trial residual formed with the base-state
      // coefficients to a residual formed with refreshed coefficients on the
      // next Newton iteration is not a consistent nonlinear merit function.
      nrtlist_coeff_->DoTaskListOneStage(stage_);
      CalculateDefectNorms(norms);
      def = norms.l2_norm;
      defmax = norms.max_norm;

      // A finite trial that already meets both requested stopping norms is a
      // solution even if its L2 merit has risen slightly from a near-root
      // iterate.  Otherwise require a decrease beyond roundoff, so an
      // unchanged defect cannot make an unconverged step appear successful.
      const Real merit_tol =
          32.0 * std::numeric_limits<Real>::epsilon()
          * std::max(std::abs(olddef), static_cast<Real>(1.0e-30));
      const bool trial_converged = !fixed_mode && meets_stopping();
      const bool trial_accepted =
          norms.finite && (trial_converged || def < olddef - merit_tol);
      const int current_trial = trial_attempt++;
      if (diagnostic_verbosity_ >= 1 && Globals::my_rank == 0) {
        const Real conv = (olddef > 0.0 ? def/olddef : 0.0);
        const Real convmax = (oldmax > 0.0 ? defmax/oldmax : 0.0);
        std::cout << "[NR_TRIAL] iteration=" << n
                  << " trial=" << current_trial
                  << " accepted=" << trial_accepted
                  << " converged_trial=" << trial_converged
                  << " finite=" << norms.finite
                  << " step_scale=" << step_scale_
                  << " coarse_correction_scale=" << coarse_corr_trial_scale
                  << " correction_strategy="
                  << pschur_driver_->CorrectionStrategyName(
                         base_extended_smoothing || use_smoothing_retry)
                  << " l2=" << def << " l2_factor=" << conv
                  << " max=" << defmax << " max_factor=" << convmax
                  << " gas_l2=" << norms.gas_l2_norm
                  << " gas_max=" << norms.gas_max_norm
                  << " radiation_l2=" << norms.radiation_l2_norm
                  << " radiation_max=" << norms.radiation_max_norm
                  << " total_energy_l2=" << norms.total_energy_l2_norm
                  << " total_energy_max=" << norms.total_energy_max_norm << std::endl;
      }
      if (diagnostic_verbosity_ >= 2) {
        Real local_absmax = -1.0;
        Real local_signed = 0.0;
        Real local_x1 = 0.0, local_x2 = 0.0, local_x3 = 0.0;
        int local_gid = -1, local_i = -1, local_j = -1, local_k = -1;
        for (auto itr = vnr_.begin(); itr < vnr_.end(); itr++) {
          NewtonRaphson *pnr = *itr;
          MeshBlock *pmb = pnr->pmy_block_;
          for (int k = pmb->ks; k <= pmb->ke; ++k) {
            for (int j = pmb->js; j <= pmb->je; ++j) {
              for (int i = pmb->is; i <= pmb->ie; ++i) {
                const Real val = pnr->def_(0, k, j, i);
                const Real aval = std::abs(val);
                if (aval > local_absmax) {
                  local_absmax = aval;
                  local_signed = val;
                  local_gid = pmb->gid;
                  local_i = i;
                  local_j = j;
                  local_k = k;
                  local_x1 = pmb->pcoord->x1v(i);
                  local_x2 = pmb->pcoord->x2v(j);
                  local_x3 = pmb->pcoord->x3v(k);
                }
              }
            }
          }
        }

        Real global_absmax = local_absmax;
        int owner_rank = (local_absmax >= 0.0 ? Globals::my_rank : nranks_);
#ifdef MPI_PARALLEL
        MPI_Allreduce(MPI_IN_PLACE, &global_absmax, 1, MPI_ATHENA_REAL, MPI_MAX,
                      MPI_COMM_NEWTON_RAPHSON);
        const Real tol = std::max(static_cast<Real>(1.0e-14),
                                  static_cast<Real>(1.0e-12)*global_absmax);
        if (std::abs(local_absmax - global_absmax) > tol) owner_rank = nranks_;
        MPI_Allreduce(MPI_IN_PLACE, &owner_rank, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_NEWTON_RAPHSON);
#endif
        Real max_info[8] = {local_signed, static_cast<Real>(local_gid),
                            static_cast<Real>(local_i), static_cast<Real>(local_j),
                            static_cast<Real>(local_k), local_x1, local_x2, local_x3};
#ifdef MPI_PARALLEL
        MPI_Bcast(max_info, 8, MPI_ATHENA_REAL, owner_rank, MPI_COMM_NEWTON_RAPHSON);
#endif
        if (Globals::my_rank == 0) {
          std::cout << "    max_defect_loc gid=" << static_cast<int>(max_info[1])
                    << " (k,j,i)=(" << static_cast<int>(max_info[4]) << ","
                    << static_cast<int>(max_info[3]) << ","
                    << static_cast<int>(max_info[2]) << ")"
                    << " x=(" << max_info[5] << "," << max_info[6] << ","
                    << max_info[7] << ")"
                    << " signed=" << max_info[0]
                    << " abs=" << global_absmax << std::endl;
        }
#ifdef MPI_PARALLEL
        // Keep the rank-0 location line and the selected owner's stencil as
        // one ordered diagnostic record in launchers that merge rank output.
        std::cout.flush();
        MPI_Barrier(MPI_COMM_NEWTON_RAPHSON);
#endif
        if (Globals::my_rank == owner_rank) {
          for (auto itr = vnr_.begin(); itr < vnr_.end(); itr++) {
            NewtonRaphson *pnr = *itr;
            if (pnr->pmy_block_->gid == static_cast<int>(max_info[1])) {
              PrintMaxDefectStencil(
                  pnr, static_cast<int>(max_info[4]), static_cast<int>(max_info[3]),
                  static_cast<int>(max_info[2]), max_info[0]);
              break;
            }
          }
        }
#ifdef MPI_PARALLEL
        std::cout.flush();
        MPI_Barrier(MPI_COMM_NEWTON_RAPHSON);
#endif
      }

      // Line search acceptance uses the combined L2 merit function.  The
      // maximum norm remains a hard stopping gate and is reported every
      // iteration, but need not be monotone while a localized defect moves.
      if (trial_accepted) {
        accepted = true;
        break;
      }

      for (auto itr = vnr_.begin(); itr < vnr_.end(); itr++) {
        NewtonRaphson *pnr = *itr;
        pnr->RestoreIterate();
      }
      // Restore the nonlinear operator as well as the iterate.  Subsequent
      // backtracking trials reuse the same linear direction, but their
      // correction must start from the base-state FLD coefficients.
      nrtlist_coeff_->DoTaskListOneStage(stage_);

      // Optional coarse-correction damping is retained as an expert fallback.
      // It is disabled by default: changing the linear solve before trying a
      // line search can replace a useful Newton direction with a much poorer
      // AMR correction.  With zero retries this falls through to ordinary
      // backtracking of the same Newton direction.
      if (pmy_mesh_->multilevel
          && pschur_driver_->SupportsCoarseCorrectionScale()
          && !base_extended_smoothing && !use_smoothing_retry
          && ncoarse_retry < mg_coarse_retry_max_
          && coarse_corr_trial_scale*mg_coarse_retry_factor_
                 >= mg_coarse_retry_min_scale_) {
        coarse_corr_trial_scale *= mg_coarse_retry_factor_;
        ++ncoarse_retry;
        solve_direction = true;
        if (diagnostic_verbosity_ >= 1 && Globals::my_rank == 0) {
          std::cout << "### Warning in NewtonRaphsonDriver::SolveIterative" << std::endl
                    << "Retrying Newton-Raphson iterate with damped coarse correction: "
                    << "previous defect norm = " << olddef
                    << ", rejected defect norm = " << def
                    << ", step scale = " << trial_scale
                    << ", coarse_correction_scale = " << coarse_corr_trial_scale
                    << ", niter = " << n << "." << std::endl;
        }
        continue;
      }

      // The fine-grid-only fallback is also opt-in.  It can diagnose an
      // SMR/AMR transfer mismatch, but must not replace the Newton direction
      // before ordinary backtracking unless explicitly requested.
      if (pmy_mesh_->multilevel && use_correction_smoothing_fallback_
          && !base_extended_smoothing && !use_smoothing_retry) {
        use_smoothing_retry = true;
        solve_direction = true;
        if (diagnostic_verbosity_ >= 1 && Globals::my_rank == 0) {
          std::cout << "### Warning in NewtonRaphsonDriver::SolveIterative" << std::endl
                    << "Retrying Newton-Raphson iterate with Schur correction smoothing: "
                    << "previous defect norm = " << olddef
                    << ", rejected defect norm = " << def
                    << ", step scale = " << trial_scale
                    << ", niter = " << n << "." << std::endl;
        }
        continue;
      }

      if (nback >= max_backtrack_ ||
          trial_scale*backtrack_factor_ < min_step_scale_) {
        const bool trial_finite = norms.finite;
        if (diagnostic_verbosity_ >= 1 && Globals::my_rank == 0) {
          std::cout << "### Warning in NewtonRaphsonDriver::SolveIterative" << std::endl
                    << "Rejecting Newton-Raphson iterate after backtracking attempts: "
                    << "defect norm = " << def
                    << ", previous defect norm = " << olddef
                    << ", last step scale = " << trial_scale
                    << ", niter = " << n << "." << std::endl;
        }
        norms = old_norms;
        def = norms.l2_norm;
        defmax = norms.max_norm;
        result.reason = !trial_finite
            ? NewtonSolveReason::final_nonfinite
            : NewtonSolveReason::backtracking_exhausted;
        break;
      }

      trial_scale *= backtrack_factor_;
      ++nback;
      if (diagnostic_verbosity_ >= 1 && Globals::my_rank == 0) {
        std::cout << "### Warning in NewtonRaphsonDriver::SolveIterative" << std::endl
                  << "Backtracking Newton-Raphson iterate: new step scale = "
                  << trial_scale << ", previous defect norm = " << olddef
                  << ", rejected defect norm = " << def
                  << ", niter = " << n << "." << std::endl;
      }
    }
    step_scale_ = 1.0;
    pschur_driver_->SetExtendedCorrectionSmoothing(base_extended_smoothing);
    pschur_driver_->SetCoarseCorrectionScale(base_coarse_corr_scale);

    if (full_solve_retry_requested_) break;

    if (!accepted) {
      // Rejected line-search trials have already been rolled back.  The
      // retained iterate may still meet an explicitly requested, looser
      // production tolerance even though the strict target was missed.
      accept_relaxed(result.reason);
      break;
    }

    ++n;
    if (initialization_step) {
      result.reason = NewtonSolveReason::dt_zero_initialization;
      result.committed = true;
      break;
    }
    if (fixed_mode) {
      if (n >= niter_) {
        result.reason = NewtonSolveReason::fixed_iterations_complete;
        result.committed = true;
        break;
      }
      continue;
    }

    if (meets_stopping()) {
      result.reason = NewtonSolveReason::converged;
      result.committed = true;
      break;
    }
    const Real convergence_factor = def/olddef;
    slow_iterations = (std::isfinite(convergence_factor)
                       && convergence_factor >= backward_stagnation_ratio_)
                          ? slow_iterations + 1 : 0;
    if (backward_retry_enabled_ && !backward_retry_active_
        && slow_iterations >= backward_stagnation_count_) {
      backward_retry_requested_ = true;
      result.reason = NewtonSolveReason::stagnation;
      break;
    }
    if (convergence_factor > 0.9) {
      if (n > 1 && (convergence_factor > 1.0
                    || std::abs(def - olddef) < 1e-12
                    || eps_ == 0.0)) {
        if (accept_relaxed(NewtonSolveReason::stagnation)) break;
        for (auto itr = vnr_.begin(); itr < vnr_.end(); itr++) {
          (*itr)->RestoreIterate();
        }
        nrtlist_coeff_->DoTaskListOneStage(stage_);
        norms = old_norms;
        def = norms.l2_norm;
        defmax = norms.max_norm;
        if (!accept_relaxed(NewtonSolveReason::stagnation))
          result.reason = NewtonSolveReason::stagnation;
        break;
      }
    }
    if (n >= nr_max_iterations_) {
      if (accept_relaxed(NewtonSolveReason::max_iterations)) break;
      for (auto itr = vnr_.begin(); itr < vnr_.end(); itr++) {
        (*itr)->RestoreIterate();
      }
      nrtlist_coeff_->DoTaskListOneStage(stage_);
      norms = old_norms;
      def = norms.l2_norm;
      defmax = norms.max_norm;
      if (!accept_relaxed(NewtonSolveReason::max_iterations))
        result.reason = NewtonSolveReason::max_iterations;
      break;
    }
  }

  if (!result.committed && result.reason == NewtonSolveReason::initial_nonfinite) {
    result.reason = fixed_mode ? NewtonSolveReason::fixed_iterations_complete
                                : NewtonSolveReason::converged;
    result.committed = true;
  }
  result.iterations = n;
  store_result_norms(norms, false);
  if (backward_retry_active_ && result.committed) {
    Real raw_total_max = 0.0, min_gas = 0.0, min_rad = 0.0;
    const bool gate_ok = result.reason == NewtonSolveReason::converged
        && BackwardErrorRetryGate(stopping_defect, raw_total_max,
                                  min_gas, min_rad);
    if (Globals::my_rank == 0)
      std::cout << "[NR_BACKWARD_RETRY_GATE] accepted=" << gate_ok
                << " raw_total_max=" << raw_total_max
                << " min_gas=" << min_gas << " min_rad=" << min_rad
                << " target=" << stopping_defect << std::endl;
    if (gate_ok) result.reason = NewtonSolveReason::accepted_backward_retry;
    else {
      result.reason = NewtonSolveReason::backward_retry_gate_failed;
      result.committed = false;
    }
  }
  // Keep the detailed per-rank failure dump for fatal failures.  In continuation
  // mode it can otherwise flood a large MPI job's log on every rejected step;
  // users can still request it explicitly with diagnostic_verbosity=2.
  if (!result.committed
      && result.reason != NewtonSolveReason::operator_retry_requested
      && norms.finite && result.final_gas_max_norm > 0.0
      && (abort_on_failure_ || diagnostic_verbosity_ >= 2)) {
    // A rejected trial leaves the defect arrays at the trial state even
    // after restoring the iterate. Reevaluate before reporting its physics.
    for (auto pnr : vnr_) {
      pnr->CalculateDefectBlock();
      pnr->PrintFailurePhysicsDebug(result.final_gas_max_norm);
    }
  }
  if (result.committed) {
    // Diagnostics need the pre-solve gas state before it is overwritten by
    // UpdateHydroVariables (the radiation old state remains in uold_).
    RunCommittedDiagnostic();
    for (auto itr = vnr_.begin(); itr < vnr_.end(); itr++) {
      (*itr)->UpdateHydroVariables();
    }
  }
  if (Globals::my_rank == 0) {
    std::cout << "[NR] status=" << NewtonSolveReasonName(result.reason)
              << " iterations=" << result.iterations
              << " initial_l2=" << result.initial_norm
              << " initial_max=" << result.initial_max_norm
              << " initial_gas_l2=" << result.initial_gas_l2_norm
              << " initial_gas_max=" << result.initial_gas_max_norm
              << " initial_radiation_l2=" << result.initial_radiation_l2_norm
              << " initial_radiation_max=" << result.initial_radiation_max_norm
              << " initial_total_energy_l2=" << result.initial_total_energy_l2_norm
              << " initial_total_energy_max=" << result.initial_total_energy_max_norm
              << " final_l2=" << result.final_norm
              << " final_max=" << result.final_max_norm
              << " final_gas_l2=" << result.final_gas_l2_norm
              << " final_gas_max=" << result.final_gas_max_norm
              << " final_radiation_l2=" << result.final_radiation_l2_norm
              << " final_radiation_max=" << result.final_radiation_max_norm
              << " final_total_energy_l2=" << result.final_total_energy_l2_norm
              << " final_total_energy_max=" << result.final_total_energy_max_norm
              << " cycle=" << pmy_mesh_->ncycle
              << " time=" << pmy_mesh_->time
              << " stage=" << stage_ << " dt=" << dt_;
    if (result.reason == NewtonSolveReason::accepted_relaxed)
      std::cout << " relaxed_from=" << NewtonSolveReasonName(result.relaxed_trigger);
    std::cout << std::endl;
  }
  return result;
}

void NewtonRaphsonDriver::RunJacobianDiagnostics() {
  for (auto pnr : vnr_) pnr->RunJacobianDiagnostic(dt_);
}

void NewtonRaphsonDriver::HandleSolveResult(const NewtonSolveResult &result) const {
  if (result.IsSuccess()) return;
  std::stringstream msg;
  const bool nonfinite = result.reason == NewtonSolveReason::initial_nonfinite
                      || result.reason == NewtonSolveReason::final_nonfinite;
  msg << (nonfinite || abort_on_failure_
              ? "### FATAL ERROR in NewtonRaphsonDriver::Solve_general"
              : "### WARNING in NewtonRaphsonDriver::Solve_general") << std::endl
      << "Newton-Raphson solve failed: " << NewtonSolveReasonName(result.reason)
      << ", iterations=" << result.iterations
      << ", initial_l2=" << result.initial_norm
      << ", cycle=" << pmy_mesh_->ncycle
      << ", time=" << std::setprecision(17) << pmy_mesh_->time
      << ", stage=" << stage_ << ", dt=" << dt_
      << ", initial_max=" << result.initial_max_norm
      << ", final_l2=" << result.final_norm
      << ", final_max=" << result.final_max_norm
      << ", final_gas_l2=" << result.final_gas_l2_norm
      << ", final_gas_max=" << result.final_gas_max_norm
      << ", final_radiation_l2=" << result.final_radiation_l2_norm
      << ", final_radiation_max=" << result.final_radiation_max_norm
      << ", final_total_energy_l2=" << result.final_total_energy_l2_norm
      << ", final_total_energy_max=" << result.final_total_energy_max_norm << std::endl;
  if (nonfinite || abort_on_failure_) ATHENA_ERROR(msg);
  if (Globals::my_rank == 0) {
    msg << "The rejected nonlinear iterate was rolled back; the implicit FLD update "
        << "is skipped for this timestep because nrfld/failure_policy=warn_keep_old."
        << std::endl;
    std::cout << msg.str();
  }
}


//----------------------------------------------------------------------------------------
//! \fn void NewtonRaphsonDriver::SolveOneCycle(bool solve_direction)
//! \brief Solve a Newton direction when requested, then apply it once

void NewtonRaphsonDriver::SolveOneCycle(bool solve_direction) {
  if (solve_direction) {
    nrtlist_coeff_->DoTaskListOneStage(stage_);
    // The linear solve historically starts from a zero correction.  Preserve
    // that behavior while retaining the result for subsequent line-search
    // trials in the same Newton iteration.
#pragma omp parallel for num_threads(nthreads_)
    for (auto itr = vnr_.begin(); itr < vnr_.end(); ++itr)
      (*itr)->delta_u_.ZeroClear();
    pschur_driver_->Solve(stage_, dt_);
    RunDirectionDiagnostic();
    if (DirectionRequiresFullRetry()) {
      full_solve_retry_requested_ = true;
      return;
    }
  }
  nrtlist_post_->DoTaskListOneStage(stage_);
  if (NRFLDPrototype::SharedCoeff())
    SyncInterfaceFaceMoments();
  return;
}

// //----------------------------------------------------------------------------------------
// //! \fn void NewtonRaphsonDriver::SolveIterative()
// //  \brief Solve iteratively until the convergence is achieved

// void NewtonRaphsonDriver::SolveIterative() {
//   int n = 0;
//   Real def = 0.0, defmax = 0.0;
//   for (int v = 0; v < nvar_; ++v) {
//     def += CalculateDefectNorm(NRNormType::l2, v);
// //    defmax = std::max(defmax, CalculateDefectNorm(NRNormType::max, v));
//   }
// //  if (Globals::my_rank == 0)
// //    std::cout << "initial defect " << def << " max " << defmax << std::endl;
//   while (def > eps_) {
//     SolveOneCycle();
//     if (matrixmode_ == 1)
//       CalculateMatrix();
//     Real olddef = def, oldmax = defmax;
//     def = 0.0, defmax = 0.0;
//     for (int v = 0; v < nvar_; ++v) {
//       def += CalculateDefectNorm(NRNormType::l2, v);
// //      defmax = std::max(defmax, CalculateDefectNorm(NRNormType::max, v));
//     }
//    if (Globals::my_rank == 0)
//      std::cout << "[debug] niter " << n << " def " << def << " convergence factor "
//                << def/olddef<< " defmax  "<< defmax << " cf "
//                <<  defmax/oldmax << std::endl;
//     if (def/olddef > 0.9) {
//       if (eps_ == 0.0) break;
//       if (Globals::my_rank == 0)
//         std::cout << "### Warning in NewtonRaphsonDriver::SolveIterative" << std::endl
//                   << "Slow multigrid convergence : defect norm = " << def
//                   << ", convergence factor = " << def/olddef << "." << std::endl;
//       if (def/olddef > 1.0) {
//         if (Globals::my_rank == 0)
//           std::cout << "### Warning in NewtonRaphsonDriver::SolveIterative" << std::endl
//                     << "NewtonRaphson is diverging: defect norm = " << def
//                     << ", convergence factor = " << def/olddef << ", and niter = " << n << "." << std::endl;
//         break;
//       }
//     }
//     // if (n > 100) {
//     if (n > 30) {
//       if (Globals::my_rank == 0) {
//         std::cout
//             << "### Warning in NewtonRaphsonDriver::SolveIterative" << std::endl
//             << "Aborting because the # iterations is too large, n > 30." << std::endl
//             << "Check the solution as it may not be accurate enough." << std::endl;
//       }
//       break;
//     }
//     n++;
//   }
//   // if (fsubtract_average_)
//   //   SubtractAverage(NRVariable::u);
//   return;
// }


// //----------------------------------------------------------------------------------------
// //! \fn void NewtonRaphsonDriver::SolveIterativeFixedTimes()
// //  \brief Solve iteratively niter_ times

// void NewtonRaphsonDriver::SolveIterativeFixedTimes() {
//   for (int n = 0; n < niter_; ++n) {
//     SolveOneCycle();
//     if (matrixmode_ == 1)
//       CalculateMatrix();
//   }
//   // if (fsubtract_average_)
//   //   SubtractAverage(NRVariable::u);
//   Real def = 0.0;
//   for (int v = 0; v < nvar_; ++v)
//     def += CalculateDefectNorm(NRNormType::l2, v);
//   if (fshowdef_ && Globals::my_rank == 0)
//     std::cout << "NewtonRaphson defect L2-norm : " << def << std::endl;

//   return;
// }


//----------------------------------------------------------------------------------------
//! \fn void NewtonRaphsonDriver::CalculateDefectNorms(NewtonResidualNorms &norms)
//! \brief calculate each block defect once and accumulate all active residual norms

void NewtonRaphsonDriver::CalculateDefectNorms(NewtonResidualNorms &norms) {
  // This routine contains the first collectives after a nonlinear trial is
  // assembled.  A rank that stalls while evaluating its local residual leaves
  // every other rank spinning inside the finite-flag MPI_Allreduce, which is
  // otherwise indistinguishable from an MPI failure.  Keep an opt-in trace
  // that brackets both the local block work and that first collective.  It is
  // intentionally controlled by an environment variable so production input
  // files and restart metadata are unchanged.
  static long long defect_norm_call = 0;
  const long long trace_call = ++defect_norm_call;
  const bool collective_trace =
      std::getenv("ATHENA_NR_COLLECTIVE_TRACE") != nullptr;
  const bool block_trace =
      std::getenv("ATHENA_NR_BLOCK_TRACE") != nullptr;
  const int nblock = static_cast<int>(vnr_.size());
  if (collective_trace) {
    std::cerr << "[NR_COLLECTIVE_TRACE] phase=local_enter"
              << " rank=" << Globals::my_rank
              << " call=" << trace_call
              << " cycle=" << pmy_mesh_->ncycle
              << " time=" << pmy_mesh_->time
              << " stage=" << stage_
              << " nblock=" << nblock << std::endl;
  }
  std::vector<Real> block_primary_l2(nblock*nvar_, 0.0);
  std::vector<Real> block_primary_max(nblock*nvar_, 0.0);
  std::vector<Real> block_gas_l2(nblock, 0.0);
  std::vector<Real> block_gas_max(nblock, 0.0);
  std::vector<int> block_primary_is_gas(nblock, 0);
  std::vector<int> block_primary_is_total_energy(nblock, 0);
  std::vector<int> block_gas_active(nblock, 0);
  std::vector<int> block_finite(nblock, 1);

#pragma omp parallel for num_threads(nthreads_)
  for (int b = 0; b < nblock; ++b) {
    NewtonRaphson *pnr = vnr_[b];
    if (block_trace) {
#pragma omp critical(nr_block_trace)
      std::cerr << "[NR_BLOCK_TRACE] phase=begin"
                << " rank=" << Globals::my_rank
                << " call=" << trace_call
                << " block_index=" << b
                << " gid=" << pnr->pmy_block_->gid << std::endl;
    }
    pnr->CalculateDefectBlock();
    block_primary_is_gas[b] = pnr->PrimaryDefectIsGas() ? 1 : 0;
    block_primary_is_total_energy[b] = pnr->PrimaryDefectIsTotalEnergy() ? 1 : 0;
    for (int v = 0; v < nvar_; ++v) {
      pnr->CalculateDefectNorms(v, block_primary_l2[b*nvar_ + v],
                                block_primary_max[b*nvar_ + v]);
      if (!std::isfinite(block_primary_l2[b*nvar_ + v])
          || !std::isfinite(block_primary_max[b*nvar_ + v])) {
        block_finite[b] = 0;
      }
    }
    bool gas_active = false;
    bool gas_finite = true;
    pnr->CalculateAdditionalDefectNorms(block_gas_l2[b], block_gas_max[b],
                                        gas_active,
                                        gas_finite);
    block_gas_active[b] = gas_active ? 1 : 0;
    if (gas_finite && gas_active
        && (!std::isfinite(block_gas_l2[b])
            || !std::isfinite(block_gas_max[b]))) {
      gas_finite = false;
    }
    if (!gas_finite) block_finite[b] = 0;
    if (block_trace) {
#pragma omp critical(nr_block_trace)
      std::cerr << "[NR_BLOCK_TRACE] phase=end"
                << " rank=" << Globals::my_rank
                << " call=" << trace_call
                << " block_index=" << b
                << " gid=" << pnr->pmy_block_->gid << std::endl;
    }
  }

  if (collective_trace) {
    std::cerr << "[NR_COLLECTIVE_TRACE] phase=local_complete"
              << " rank=" << Globals::my_rank
              << " call=" << trace_call << std::endl;
  }

  Real gas_sum = 0.0;
  Real radiation_sum = 0.0;
  Real total_energy_sum = 0.0;
  Real gas_max = 0.0;
  Real radiation_max = 0.0;
  Real total_energy_max = 0.0;
  bool finite = true;
  for (int b = 0; b < nblock; ++b) {
    finite = finite && (block_finite[b] != 0);
    for (int v = 0; v < nvar_; ++v) {
      if (block_primary_is_gas[b] != 0) {
        gas_sum += block_primary_l2[b*nvar_ + v];
        gas_max = std::max(gas_max, block_primary_max[b*nvar_ + v]);
      } else if (block_primary_is_total_energy[b] != 0) {
        total_energy_sum += block_primary_l2[b*nvar_ + v];
        total_energy_max = std::max(total_energy_max, block_primary_max[b*nvar_ + v]);
      } else {
        radiation_sum += block_primary_l2[b*nvar_ + v];
        radiation_max = std::max(radiation_max, block_primary_max[b*nvar_ + v]);
      }
    }
    if (block_gas_active[b] != 0) {
      gas_sum += block_gas_l2[b];
      gas_max = std::max(gas_max, block_gas_max[b]);
    }
  }
#ifdef MPI_PARALLEL
  int finite_int = finite ? 1 : 0;
  if (collective_trace) {
    std::cerr << "[NR_COLLECTIVE_TRACE] phase=finite_reduce_enter"
              << " rank=" << Globals::my_rank
              << " call=" << trace_call
              << " finite=" << finite_int << std::endl;
  }
  MPI_Allreduce(MPI_IN_PLACE, &finite_int, 1, MPI_INT, MPI_MIN,
                MPI_COMM_NEWTON_RAPHSON);
  if (collective_trace) {
    std::cerr << "[NR_COLLECTIVE_TRACE] phase=finite_reduce_complete"
              << " rank=" << Globals::my_rank
              << " call=" << trace_call
              << " finite=" << finite_int << std::endl;
  }
  finite = (finite_int != 0);
#endif
  const Real vol = (pmy_mesh_->mesh_size.x1max-pmy_mesh_->mesh_size.x1min)
                 * (pmy_mesh_->mesh_size.x2max-pmy_mesh_->mesh_size.x2min)
                 * (pmy_mesh_->mesh_size.x3max-pmy_mesh_->mesh_size.x3min);
  for (Real *value : {&gas_sum, &radiation_sum, &total_energy_sum}) {
#ifdef MPI_PARALLEL
    MPI_Allreduce(MPI_IN_PLACE, value, 1, MPI_ATHENA_REAL, MPI_SUM,
                  MPI_COMM_NEWTON_RAPHSON);
#endif
  }
  for (Real *value : {&gas_max, &radiation_max, &total_energy_max}) {
#ifdef MPI_PARALLEL
    MPI_Allreduce(MPI_IN_PLACE, value, 1, MPI_ATHENA_REAL, MPI_MAX,
                  MPI_COMM_NEWTON_RAPHSON);
#endif
  }
  norms.gas_l2_norm = std::sqrt(gas_sum/vol);
  norms.radiation_l2_norm = std::sqrt(radiation_sum/vol);
  norms.gas_max_norm = gas_max;
  norms.radiation_max_norm = radiation_max;
  norms.total_energy_l2_norm = std::sqrt(total_energy_sum/vol);
  norms.total_energy_max_norm = total_energy_max;
  norms.l2_norm = std::sqrt((gas_sum + radiation_sum + total_energy_sum)/vol);
  norms.max_norm = std::max(gas_max, std::max(radiation_max, total_energy_max));
  if (!std::isfinite(norms.gas_l2_norm)
      || !std::isfinite(norms.radiation_l2_norm)
      || !std::isfinite(norms.l2_norm)
      || !std::isfinite(norms.gas_max_norm)
      || !std::isfinite(norms.radiation_max_norm)
      || !std::isfinite(norms.total_energy_l2_norm)
      || !std::isfinite(norms.total_energy_max_norm)
      || !std::isfinite(norms.max_norm)) {
    finite = false;
  }
#ifdef MPI_PARALLEL
  int finite_int_final = finite ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &finite_int_final, 1, MPI_INT, MPI_MIN,
                MPI_COMM_NEWTON_RAPHSON);
  finite = (finite_int_final != 0);
#endif
  norms.finite = finite;
}

// //----------------------------------------------------------------------------------------
// //! \fn void NewtonRaphsonDriver::CalculateMatrix()
// //! \brief Calculate Matrix elements

// void NewtonRaphsonDriver::CalculateMatrix() {
//   if (nmatrix_ == 0)
//     return;
//   // RestrictInitialData();
//   // if (current_level_ >= nrootlevel_ + nreflevel_ - 1) {
// #pragma omp parallel for num_threads(nthreads_)
//     for (auto itr = vnr_.begin(); itr < vnr_.end(); itr++) {
//       NewtonRaphson *pnr = *itr;
//       pnr->CalculateMatrixBlock();
//     }
//   // }
//   return;
// }
