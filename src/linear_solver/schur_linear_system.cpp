#include <utility>
#include <vector>

#include "linearMG/linearMG.hpp"
#include "schur_linear_system.hpp"

std::vector<MeshBlock *> SchurLinearSystem::OwnedBlocks(linearMGDriver &driver) {
  std::vector<MeshBlock *> blocks;
  blocks.reserve(driver.vmg_.size());
  for (auto *base : driver.vmg_)
    blocks.push_back(static_cast<linearMG*>(base)->pmy_block_);
  return blocks;
}

SchurLinearSystem::SchurLinearSystem(linearMGDriver &driver, int stage, bool compact)
    : driver_(driver), stage_(stage), vectors_(OwnedBlocks(driver),compact) {}

void SchurLinearSystem::ReadRhs(SchurBlockVector &rhs) const {
  for (std::size_t q = 0; q < rhs.size(); ++q) {
    linearMG *pmg = static_cast<linearMG*>(driver_.vmg_[q]);
    MeshBlock *block = pmg->pmy_block_;
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i)
          vectors_.At(rhs,q,k,j,i) = pmg->pnr_->src_(k,j,i);
  }
}

void SchurLinearSystem::Apply(const SchurBlockVector &x,
                              SchurBlockVector &out) const {
  driver_.ApplySchurOperator(x,out,vectors_,stage_);
}

void SchurLinearSystem::ApplyPreconditioner(const SchurPreconditioner &pc,
                                            const SchurBlockVector &rhs,
                                            SchurBlockVector &out,
                                            int &calls) const {
  pc.ApplyNative(driver_,rhs,out,calls);
}

void SchurLinearSystem::StoreCorrection(const SchurBlockVector &x) const {
  driver_.LoadSchurCorrection(x,vectors_,stage_);
}
