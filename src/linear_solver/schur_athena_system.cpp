#include <stdexcept>
#include <utility>
#include <vector>

#include "linearMG/linearMG.hpp"
#include "schur_athena_system.hpp"

std::vector<MeshBlock *> AthenaSchurLinearSystem::OwnedBlocks(linearMGDriver &driver) {
  std::vector<MeshBlock *> blocks;
  blocks.reserve(driver.vmg_.size());
  for (auto *base : driver.vmg_)
    blocks.push_back(static_cast<linearMG*>(base)->pmy_block_);
  return blocks;
}

AthenaSchurLinearSystem::AthenaSchurLinearSystem(linearMGDriver &driver, int stage,
                                                bool compact)
    : driver_(driver), stage_(stage), blocks_(OwnedBlocks(driver)),
      options_{driver.fgmres_threshold_, driver.fgmres_roundoff_cap_,
               driver.fgmres_precision_floor_factor_, driver.fgmres_restart_,
               driver.fgmres_max_iterations_, driver.fgmres_mg_vcycles_,
               driver.fgmres_linearity_check_,
               driver.fgmres_linearity_check_each_solve_,
               driver.fgmres_backward_error_diagnostics_, compact,
               driver.fgmres_reuse_basis_, driver.fgmres_batched_reductions_},
      vectors_(blocks_,compact) {}

const AthenaArray<Real> &AthenaSchurLinearSystem::Coefficients(std::size_t block) const {
  return static_cast<linearMG*>(driver_.vmg_[block])->pnr_->coeff_;
}

const AthenaArray<Real> &AthenaSchurLinearSystem::Correction(std::size_t block) const {
  return static_cast<linearMG*>(driver_.vmg_[block])->pnr_->delta_u_;
}

Real AthenaSchurLinearSystem::TimeStep() const { return driver_.dt_; }
int AthenaSchurLinearSystem::Cycle() const { return driver_.pmy_mesh_->ncycle; }
bool AthenaSchurLinearSystem::Multilevel() const { return driver_.pmy_mesh_->multilevel; }

void AthenaSchurLinearSystem::ReadRhs(SchurBlockVector &rhs) const {
  for (std::size_t q = 0; q < rhs.size(); ++q) {
    linearMG *pmg = static_cast<linearMG*>(driver_.vmg_[q]);
    MeshBlock *block = pmg->pmy_block_;
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i)
          vectors_.At(rhs,q,k,j,i) = pmg->pnr_->src_(k,j,i);
  }
}

void AthenaSchurLinearSystem::Apply(const SchurBlockVector &x,
                                    SchurBlockVector &out) const {
  driver_.ApplySchurOperator(x,out,vectors_,stage_);
}

void AthenaSchurLinearSystem::StoreCorrection(const SchurBlockVector &x) const {
  driver_.LoadSchurCorrection(x,vectors_,stage_);
}

void AthenaSchurLinearSystem::ApplyBackendPreconditioner(
    const SchurPreconditioner &pc, const SchurBlockVector &rhs,
    SchurBlockVector &out, int &calls) const {
  if (pc.Name() == "jacobi") {
    driver_.ApplyJacobiPreconditioner(rhs,out,calls);
  } else if (pc.Name() == "mg_vcycle") {
    driver_.ApplyMGPreconditioner(rhs,out,calls);
  } else {
    throw std::invalid_argument("unsupported Athena Schur preconditioner: "
                                + pc.Name());
  }
}

void AthenaSchurLinearSystem::SolveDirectMG() const { driver_.SolveMG(); }
void AthenaSchurLinearSystem::SolveUniformPCG() const {
  driver_.SolveUniformPCG(stage_);
}
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
void AthenaSchurLinearSystem::SolveLis() const { driver_.SolveLisUser(stage_); }
#endif
