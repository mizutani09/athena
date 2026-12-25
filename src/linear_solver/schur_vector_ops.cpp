#include <algorithm>
#include <cmath>
#include <utility>

#include "../mesh/mesh.hpp"
#include "schur_vector_ops.hpp"
#include "../utils/wor236_profile.hpp"

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

SchurBlockVector SchurVectorOps::Make() const {
  SchurBlockVector value;
  value.reserve(blocks_.size());
  for (MeshBlock *block : blocks_) {
    value.emplace_back();
    if (compact_)
      value.back().NewAthenaArray(block->block_size.nx3, block->block_size.nx2,
                                  block->block_size.nx1);
    else
      value.back().NewAthenaArray(block->ncells3, block->ncells2, block->ncells1);
    value.back().ZeroClear();
  }
  return value;
}

Real &SchurVectorOps::At(SchurBlockVector &x, std::size_t b,
                        int k, int j, int i) const {
  MeshBlock *block = blocks_[b];
  return compact_ ? x[b](k-block->ks,j-block->js,i-block->is) : x[b](k,j,i);
}

Real SchurVectorOps::At(const SchurBlockVector &x, std::size_t b,
                       int k, int j, int i) const {
  MeshBlock *block = blocks_[b];
  return compact_ ? x[b](k-block->ks,j-block->js,i-block->is) : x[b](k,j,i);
}

void SchurVectorOps::Copy(SchurBlockVector &dst, const SchurBlockVector &src) const {
  for (std::size_t b=0; b<dst.size(); ++b) dst[b] = src[b];
}

void SchurVectorOps::Scale(SchurBlockVector &x, Real factor) const {
  for (std::size_t b=0; b<x.size(); ++b) {
    MeshBlock *block = blocks_[b];
    for (int k=block->ks; k<=block->ke; ++k)
      for (int j=block->js; j<=block->je; ++j)
        for (int i=block->is; i<=block->ie; ++i)
          At(x,b,k,j,i) *= factor;
  }
}

void SchurVectorOps::Axpy(SchurBlockVector &y, Real factor,
                          const SchurBlockVector &x) const {
  for (std::size_t b=0; b<y.size(); ++b) {
    MeshBlock *block = blocks_[b];
    for (int k=block->ks; k<=block->ke; ++k)
      for (int j=block->js; j<=block->je; ++j)
        for (int i=block->is; i<=block->ie; ++i)
          At(y,b,k,j,i) += factor*At(x,b,k,j,i);
  }
}

long double SchurVectorOps::LocalDot(const SchurBlockVector &x,
                                    const SchurBlockVector &y) const {
  long double sum = 0.0L;
  for (std::size_t b=0; b<x.size(); ++b) {
    MeshBlock *block = blocks_[b];
    for (int k=block->ks; k<=block->ke; ++k)
      for (int j=block->js; j<=block->je; ++j)
        for (int i=block->is; i<=block->ie; ++i)
          sum += static_cast<long double>(At(x,b,k,j,i))*At(y,b,k,j,i);
  }
  return sum;
}

void SchurVectorOps::Reduce(long double &value) {
  ++reduction_calls_;
#ifdef MPI_PARALLEL
  Wor236Scope profile_part(Wor236Profile::reduction);
  MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_LONG_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
}

void SchurVectorOps::ReduceMany(std::vector<long double> &values) {
  if (values.empty()) return;
  ++reduction_calls_;
#ifdef MPI_PARALLEL
  Wor236Scope profile_part(Wor236Profile::reduction);
  MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()),
                MPI_LONG_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
}

long double SchurVectorOps::Dot(const SchurBlockVector &x,
                               const SchurBlockVector &y) {
  long double value = LocalDot(x,y);
  Reduce(value);
  return value;
}

long double SchurVectorOps::Norm(const SchurBlockVector &x) {
  return std::sqrt(std::max(Dot(x,x), 0.0L));
}
