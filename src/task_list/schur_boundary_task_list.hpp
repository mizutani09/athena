#ifndef TASK_LIST_SCHUR_BOUNDARY_TASK_LIST_HPP_
#define TASK_LIST_SCHUR_BOUNDARY_TASK_LIST_HPP_
//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file schur_boundary_task_list.hpp
//! \brief exchange and fill Newton-Schur correction boundaries

// C headers

// C++ headers
#include <cstdint>      // std::uint64_t

// Athena++ headers
#include "../athena.hpp"
#include "task_list.hpp"

// forward declarations
class Mesh;
class MeshBlock;

//----------------------------------------------------------------------------------------
//! \class SchurCorrectionBoundaryTaskList
//! \brief data and function definitions for SchurCorrectionBoundaryTaskList derived class

class SchurCorrectionBoundaryTaskList : public TaskList {
 public:
  SchurCorrectionBoundaryTaskList(ParameterInput *pin, Mesh *pm);

  // functions
  TaskStatus ClearBoundary(MeshBlock *pmb, int stage);
  TaskStatus SendBoundary(MeshBlock *pmb, int stage);
  TaskStatus ReceiveBoundary(MeshBlock *pmb, int stage);
  TaskStatus SetBoundary(MeshBlock *pmb, int stage);
  TaskStatus ProlongateBoundary(MeshBlock *pmb, int stage);
  TaskStatus PhysicalBoundary(MeshBlock *pmb, int stage);

 private:
  void AddTask(const TaskID& id, const TaskID& dep) override;
  void StartupTaskList(MeshBlock *pmb, int stage) override;
  bool constant_correction_prolongation_{false};
  bool tangent_correction_prolongation_{false};
};


//----------------------------------------------------------------------------------------
//! 64-bit integers with "1" in different bit positions used to ID  each hydro task.
namespace SchurCorrectionBoundaryTaskNames {
const TaskID NONE(0);
const TaskID CLEAR_DATA(1);

const TaskID SEND_DATA_BND(2);
const TaskID RECV_DATA_BND(3);
const TaskID SETB_DATA_BND(4);
const TaskID PROLONG_DATA_BND(5);
const TaskID DATA_PHYS_BND(6);
}
#endif // TASK_LIST_SCHUR_BOUNDARY_TASK_LIST_HPP_
