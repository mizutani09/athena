//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file schur_boundary_task_list.cpp
//! \brief exchange and fill Newton-Schur correction boundaries

// C headers

// C++ headers
#include <iostream>   // endl
#include <sstream>    // sstream
#include <stdexcept>  // runtime_error
#include <string>     // c_str()

// Athena++ headers
#include "../athena.hpp"
#include "../gravity/gravity.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"
#include "../newton_raphson/Newton_Raphson.hpp"
#include "schur_boundary_task_list.hpp"
#include "task_list.hpp"

//----------------------------------------------------------------------------------------
//! SchurCorrectionBoundaryTaskList constructor

SchurCorrectionBoundaryTaskList::SchurCorrectionBoundaryTaskList(ParameterInput *pin, Mesh *pm) {
  std::string correction_prolongation = pin->GetOrAddString(
      "nrfld", "amr_correction_prolongation", "minmod");
  if (correction_prolongation == "constant") {
    constant_correction_prolongation_ = true;
  } else if (correction_prolongation == "tangent") {
    tangent_correction_prolongation_ = true;
  } else if (correction_prolongation != "minmod") {
    std::stringstream msg;
    msg << "### FATAL ERROR in SchurCorrectionBoundaryTaskList" << std::endl
        << "nrfld/amr_correction_prolongation must be minmod, constant, or tangent."
        << std::endl;
    ATHENA_ERROR(msg);
  }
  {using namespace SchurCorrectionBoundaryTaskNames; // NOLINT (build/namespace)
    AddTask(SEND_DATA_BND,NONE);
    AddTask(RECV_DATA_BND,NONE);
    AddTask(SETB_DATA_BND,(RECV_DATA_BND|SEND_DATA_BND));
    if (pm->multilevel) {
      AddTask(PROLONG_DATA_BND,SETB_DATA_BND);
      AddTask(DATA_PHYS_BND,PROLONG_DATA_BND);
    } else {
      AddTask(DATA_PHYS_BND,SETB_DATA_BND);
    }
    AddTask(CLEAR_DATA, DATA_PHYS_BND);
  } // end of using namespace block
}

//----------------------------------------------------------------------------------------
//! \fn void SchurCorrectionBoundaryTaskList::AddTask(const TaskID& id, const TaskID& dep)
//! \brief Sets id and dependency for "ntask" member of task_list_ array, then iterates
//! value of ntask.

void SchurCorrectionBoundaryTaskList::AddTask(const TaskID& id, const TaskID& dep) {
  task_list_[ntasks].task_id=id;
  task_list_[ntasks].dependency=dep;

  using namespace SchurCorrectionBoundaryTaskNames; // NOLINT (build/namespace)
  if (id == CLEAR_DATA) {
    task_list_[ntasks].TaskFunc=
        static_cast<TaskStatus (TaskList::*)(MeshBlock*,int)>
        (&SchurCorrectionBoundaryTaskList::ClearBoundary);
  } else if (id == SEND_DATA_BND) {
    task_list_[ntasks].TaskFunc=
        static_cast<TaskStatus (TaskList::*)(MeshBlock*,int)>
        (&SchurCorrectionBoundaryTaskList::SendBoundary);
  } else if (id == RECV_DATA_BND) {
    task_list_[ntasks].TaskFunc=
        static_cast<TaskStatus (TaskList::*)(MeshBlock*,int)>
        (&SchurCorrectionBoundaryTaskList::ReceiveBoundary);
  } else if (id == SETB_DATA_BND) {
    task_list_[ntasks].TaskFunc=
        static_cast<TaskStatus (TaskList::*)(MeshBlock*,int)>
        (&SchurCorrectionBoundaryTaskList::SetBoundary);
  } else if (id == PROLONG_DATA_BND) {
    task_list_[ntasks].TaskFunc=
        static_cast<TaskStatus (TaskList::*)(MeshBlock*,int)>
        (&SchurCorrectionBoundaryTaskList::ProlongateBoundary);
  } else if (id == DATA_PHYS_BND) {
    task_list_[ntasks].TaskFunc=
        static_cast<TaskStatus (TaskList::*)(MeshBlock*,int)>
        (&SchurCorrectionBoundaryTaskList::PhysicalBoundary);
  } else {
    std::stringstream msg;
    msg << "### FATAL ERROR in SchurCorrectionBoundaryTaskList::AddTask" << std::endl
        << "Invalid Task is specified" << std::endl;
    ATHENA_ERROR(msg);
  }
  ntasks++;
  return;
}

void SchurCorrectionBoundaryTaskList::StartupTaskList(MeshBlock *pmb, int stage) {
  // std::cout << "In SchurCorrectionBoundaryTaskList::StartupTaskList" << std::endl;
  pmb->pnr->delta_bvar.StartReceiving(BoundaryCommSubset::all);
  // std::cout << "SchurCorrectionBoundaryTaskList startup tasks done at " << Globals::my_rank << " gid "
  //           << pmb->gid << std::endl;
  return;
}

TaskStatus SchurCorrectionBoundaryTaskList::ClearBoundary(MeshBlock *pmb, int stage) {
  // std::cout << "Clearing LinearMG boundary buffers." << std::endl;
  pmb->pnr->delta_bvar.ClearBoundary(BoundaryCommSubset::all);
  // std::cout << "LinearMG boundary buffers cleared." << std::endl;
  return TaskStatus::success;
}

TaskStatus SchurCorrectionBoundaryTaskList::SendBoundary(MeshBlock *pmb, int stage) {
  // std::cout << "Sending LinearMG boundary buffers." << std::endl;
  pmb->pnr->delta_bvar.SendBoundaryBuffers();
  // std::cout << "LinearMG boundary buffers sent." << std::endl;
  return TaskStatus::success;
}

TaskStatus SchurCorrectionBoundaryTaskList::ReceiveBoundary(MeshBlock *pmb,
                                                               int stage) {
  // std::cout << "Receiving LinearMG boundary buffers." << std::endl;
  bool ret = pmb->pnr->delta_bvar.ReceiveBoundaryBuffers();
  if (!ret)
    return TaskStatus::fail;
  // std::cout << "LinearMG boundary buffers received." << std::endl;
  return TaskStatus::success;
}

TaskStatus SchurCorrectionBoundaryTaskList::SetBoundary(MeshBlock *pmb, int stage) {
  // std::cout << "Setting LinearMG boundary." << std::endl;
  pmb->pnr->delta_bvar.SetBoundaries();
  // std::cout << "LinearMG boundary set." <<std::endl;
  return TaskStatus::success;
}

TaskStatus SchurCorrectionBoundaryTaskList::ProlongateBoundary(MeshBlock *pmb,
                                                              int stage) {
  // std::cout << "Prolongate LinearMG." << std::endl;
  pmb->pbval->ProlongateBoundariesPostMG(
      &(pmb->pnr->delta_bvar), constant_correction_prolongation_,
      tangent_correction_prolongation_, &(pmb->pnr->coarse_u_));
  // std::cout << "LinearMG Prolongated" << std::endl;
  return TaskStatus::success;
}

TaskStatus SchurCorrectionBoundaryTaskList::PhysicalBoundary(MeshBlock *pmb, int stage) {
  AthenaArray<Real> &delta = pmb->pnr->delta_u_;
  const int is = pmb->is, ie = pmb->ie;
  const int js = pmb->js, je = pmb->je;
  const int ks = pmb->ks, ke = pmb->ke;
  const BoundaryFlag *bc = pmb->pbval->block_bcs;
  auto outflow_correction = [&](BoundaryFace face) {
    return !pmb->pmy_mesh->multilevel
        && pmb->pmy_mesh->mesh_bcs[face] == BoundaryFlag::outflow;
  };
  // A zero-gradient full-state outflow boundary has a zero-gradient Newton
  // correction. Keep the established zero-value correction for other faces.
  // The direct MG hierarchy retains its own physical boundary callbacks.
  if (!pmb->pmy_mesh->multilevel) {
    const BoundaryFlag *mesh_bc = pmb->pmy_mesh->mesh_bcs;
    auto &bvar = pmb->pnr->delta_bvar;
    if (bc[inner_x1] != BoundaryFlag::block && mesh_bc[inner_x1] == BoundaryFlag::outflow)
      bvar.OutflowInnerX1(0, 0, is, js, je, ks, ke, NGHOST);
    if (bc[outer_x1] != BoundaryFlag::block && mesh_bc[outer_x1] == BoundaryFlag::outflow)
      bvar.OutflowOuterX1(0, 0, ie, js, je, ks, ke, NGHOST);
    if (bc[inner_x2] != BoundaryFlag::block && mesh_bc[inner_x2] == BoundaryFlag::outflow)
      bvar.OutflowInnerX2(0, 0, is, ie, js, ks, ke, NGHOST);
    if (bc[outer_x2] != BoundaryFlag::block && mesh_bc[outer_x2] == BoundaryFlag::outflow)
      bvar.OutflowOuterX2(0, 0, is, ie, je, ks, ke, NGHOST);
    if (bc[inner_x3] != BoundaryFlag::block && mesh_bc[inner_x3] == BoundaryFlag::outflow)
      bvar.OutflowInnerX3(0, 0, is, ie, js, je, ks, NGHOST);
    if (bc[outer_x3] != BoundaryFlag::block && mesh_bc[outer_x3] == BoundaryFlag::outflow)
      bvar.OutflowOuterX3(0, 0, is, ie, js, je, ke, NGHOST);
  }
  if (bc[inner_x1] != BoundaryFlag::block && bc[inner_x1] != BoundaryFlag::periodic
      && !outflow_correction(inner_x1))
    for (int k=0; k<delta.GetDim3(); ++k) for (int j=0; j<delta.GetDim2(); ++j)
      for (int i=0; i<is; ++i) delta(k,j,i) = 0.0;
  if (bc[outer_x1] != BoundaryFlag::block && bc[outer_x1] != BoundaryFlag::periodic
      && !outflow_correction(outer_x1))
    for (int k=0; k<delta.GetDim3(); ++k) for (int j=0; j<delta.GetDim2(); ++j)
      for (int i=ie+1; i<delta.GetDim1(); ++i) delta(k,j,i) = 0.0;
  if (bc[inner_x2] != BoundaryFlag::block && bc[inner_x2] != BoundaryFlag::periodic
      && !outflow_correction(inner_x2))
    for (int k=0; k<delta.GetDim3(); ++k) for (int j=0; j<js; ++j)
      for (int i=0; i<delta.GetDim1(); ++i) delta(k,j,i) = 0.0;
  if (bc[outer_x2] != BoundaryFlag::block && bc[outer_x2] != BoundaryFlag::periodic
      && !outflow_correction(outer_x2))
    for (int k=0; k<delta.GetDim3(); ++k) for (int j=je+1; j<delta.GetDim2(); ++j)
      for (int i=0; i<delta.GetDim1(); ++i) delta(k,j,i) = 0.0;
  if (bc[inner_x3] != BoundaryFlag::block && bc[inner_x3] != BoundaryFlag::periodic
      && !outflow_correction(inner_x3))
    for (int k=0; k<ks; ++k) for (int j=0; j<delta.GetDim2(); ++j)
      for (int i=0; i<delta.GetDim1(); ++i) delta(k,j,i) = 0.0;
  if (bc[outer_x3] != BoundaryFlag::block && bc[outer_x3] != BoundaryFlag::periodic
      && !outflow_correction(outer_x3))
    for (int k=ke+1; k<delta.GetDim3(); ++k) for (int j=0; j<delta.GetDim2(); ++j)
      for (int i=0; i<delta.GetDim1(); ++i) delta(k,j,i) = 0.0;
  return TaskStatus::next;
}
