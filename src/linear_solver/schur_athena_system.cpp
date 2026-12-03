#include <stdexcept>
#include <utility>
#include <vector>

#include "linearMG/linearMG.hpp"
#include "schur_athena_system.hpp"

std::vector<MeshBlock *> AthenaSchurLinearSystem::OwnedBlocks(SchurLinearSolverDriver &driver) {
  std::vector<MeshBlock *> blocks;
  blocks.reserve(driver.pmy_mesh_->nblocal);
  for (int b = 0; b < driver.pmy_mesh_->nblocal; ++b)
    blocks.push_back(driver.pmy_mesh_->my_blocks(b));
  return blocks;
}

AthenaSchurLinearSystem::AthenaSchurLinearSystem(SchurLinearSolverDriver &driver, int stage,
                                                bool compact)
    : driver_(driver), stage_(stage), blocks_(OwnedBlocks(driver)),
      options_(driver.solver_options_),
      vectors_(blocks_,compact) {}

const AthenaArray<Real> &AthenaSchurLinearSystem::Coefficients(std::size_t block) const {
  return blocks_[block]->pnr->coeff_;
}

const AthenaArray<Real> &AthenaSchurLinearSystem::Correction(std::size_t block) const {
  return blocks_[block]->pnr->delta_u_;
}

Real AthenaSchurLinearSystem::TimeStep() const { return driver_.dt_; }
int AthenaSchurLinearSystem::Cycle() const { return driver_.pmy_mesh_->ncycle; }
bool AthenaSchurLinearSystem::Multilevel() const { return driver_.pmy_mesh_->multilevel; }

void AthenaSchurLinearSystem::ReadRhs(SchurBlockVector &rhs) const {
  for (std::size_t q = 0; q < rhs.size(); ++q) {
    MeshBlock *block = blocks_[q];
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i)
          vectors_.At(rhs,q,k,j,i) = block->pnr->src_(k,j,i);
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

void AthenaSchurLinearSystem::SolveDirectMG() const {
  driver_.SolveMG();
  if (driver_.handoff_diagnostics_
      && driver_.handoff_diagnostic_count_ < driver_.handoff_diagnostic_limit_)
    driver_.PrintHandoffDiagnostic("mg_end", true);
#pragma omp parallel for num_threads(driver_.nthreads_)
  for (auto itr = driver_.vmg_.begin(); itr < driver_.vmg_.end(); ++itr) {
    linearMG *pmg = static_cast<linearMG*>(*itr);
    pmg->RetrieveResult(pmg->pnr_->delta_u_, 0, NGHOST);
  }
}
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
void AthenaSchurLinearSystem::SolveLis(const SchurLisOptions &options) const {
  driver_.SolveLisUser(stage_,options);
}
#endif
