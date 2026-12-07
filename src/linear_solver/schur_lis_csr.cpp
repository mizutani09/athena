// Uniform periodic CSR layout and assembly for the optional Lis backend.
#include <cstdint>
#include <limits>
#include <vector>

#include "../globals.hpp"
#include "../linear_solver/linear_solver.hpp"
#include "../mesh/mesh.hpp"
#include "../newton_raphson/Newton_Raphson.hpp"
#include "schur_lis_bridge.hpp"

#ifdef NRFLD_LIS_MPI
#include <mpi.h>
#endif

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
std::vector<int> SchurLisBridge::ValidateCsrLayout(
    Mesh *mesh, const UserContext &context) {
  std::vector<int> root_gid_by_flat;
  // A direct seven-point CSR row is exact only on a uniform periodic mesh.
  // This gate keeps coarse/fine transfers and physical boundary stencils in
  // Athena++'s matrix-free path until they have a separate row audit.
  const int bx = mesh->block_size.nx1;
  const int by = mesh->block_size.nx2;
  const int bz = mesh->block_size.nx3;
  const std::int64_t cells_per_block = static_cast<std::int64_t>(bx)*by*bz;
  const std::int64_t root_blocks = static_cast<std::int64_t>(
      mesh->nrbx1)*mesh->nrbx2*mesh->nrbx3;
  bool invalid = mesh->multilevel || bx < 3
      || (mesh->mesh_size.nx2 > 1 && by < 3)
      || (mesh->mesh_size.nx3 > 1 && bz < 3)
      || root_blocks != mesh->nbtotal
      || root_blocks*cells_per_block > std::numeric_limits<LIS_INT>::max();
  for (int face = 0; face < 6; ++face)
    invalid = invalid || mesh->mesh_bcs[face] != BoundaryFlag::periodic;
  if (!invalid) {
    root_gid_by_flat.assign(mesh->nbtotal,-1);
    for (int gid = 0; gid < mesh->nbtotal; ++gid) {
      const LogicalLocation &loc = mesh->loclist[gid];
      if (loc.level != mesh->root_level || loc.lx1 < 0 || loc.lx2 < 0
          || loc.lx3 < 0 || loc.lx1 >= mesh->nrbx1
          || loc.lx2 >= mesh->nrbx2 || loc.lx3 >= mesh->nrbx3) {
        invalid = true;
        break;
      }
      const std::int64_t flat =
          (loc.lx3*mesh->nrbx2+loc.lx2)*mesh->nrbx1+loc.lx1;
      if (root_gid_by_flat[flat] != -1) {invalid = true; break;}
      root_gid_by_flat[flat] = gid;
    }
    for (int gid : root_gid_by_flat) invalid = invalid || gid < 0;
    for (std::size_t block = 0; block < context.blocks.size(); ++block) {
      MeshBlock *pmb = context.blocks[block];
      invalid = invalid || pmb->gid != mesh->nslist[Globals::my_rank]
                                   + static_cast<int>(block)
          || pmb->block_size.nx1 != bx || pmb->block_size.nx2 != by
          || pmb->block_size.nx3 != bz;
    }
  }
#ifdef NRFLD_LIS_MPI
  const int local_invalid_csr = invalid ? 1 : 0;
  int any_invalid_csr = 0;
  MPI_Allreduce(&local_invalid_csr,&any_invalid_csr,1,MPI_INT,MPI_MAX,
                MPI_COMM_WORLD);
  invalid = any_invalid_csr != 0;
#endif
  if (invalid) ConfigurationError(
      "Lis CSR experiment requires uniform periodic root blocks, "
      "contiguous rank-owned GIDs, and a supported global LIS_INT range.");
  return root_gid_by_flat;
}

LIS_INT SchurLisBridge::AssembleCsr(
    Mesh *mesh, const UserContext &context,
    const std::vector<int> &root_gid_by_flat, LIS_MATRIX A) {
  LIS_INT err = LIS_SUCCESS;
  const int bx = mesh->block_size.nx1;
  const int by = mesh->block_size.nx2;
  const int bz = mesh->block_size.nx3;
  const LIS_INT cells_per_block = bx*by*bz;
  const int nx = mesh->mesh_size.nx1;
  const int ny = mesh->mesh_size.nx2;
  const int nz = mesh->mesh_size.nx3;
  auto column = [&](int gi, int gj, int gk) -> LIS_INT {
    if (gi < 0) gi += nx;
    if (gi >= nx) gi -= nx;
    if (gj < 0) gj += ny;
    if (gj >= ny) gj -= ny;
    if (gk < 0) gk += nz;
    if (gk >= nz) gk -= nz;
    const int flat = ((gk/bz)*mesh->nrbx2+gj/by)*mesh->nrbx1+gi/bx;
    const int gid = root_gid_by_flat[flat];
    return gid*cells_per_block + ((gk%bz)*by+gj%by)*bx+gi%bx;
  };
  auto add = [&](LIS_INT row, LIS_INT col, Real value) {
    if (!err && value != 0.0)
      err = lis_matrix_set_value(LIS_INS_VALUE,row,col,value,A);
  };
  for (std::size_t block_index = 0; block_index < context.blocks.size(); ++block_index) {
    MeshBlock *block = context.blocks[block_index];
    const LogicalLocation &loc = block->loc;
    const AthenaArray<Real> &c = block->pnr->coeff_;
    const Real fac = context.factors[block_index];
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i) {
          const int gi = loc.lx1*bx+i-block->is;
          const int gj = loc.lx2*by+j-block->js;
          const int gk = loc.lx3*bz+k-block->ks;
          const LIS_INT row = block->gid*cells_per_block
              + ((k-block->ks)*by+j-block->js)*bx+i-block->is;
          add(row,column(gi,gj,gk),
              fac*c(linearSolver::DCCF,k,j,i)+c(linearSolver::DCCS,k,j,i));
          add(row,column(gi-1,gj,gk),
              fac*c(linearSolver::DXMF,k,j,i)+c(linearSolver::DXMS,k,j,i));
          add(row,column(gi+1,gj,gk),
              fac*c(linearSolver::DXPF,k,j,i)+c(linearSolver::DXPS,k,j,i));
          add(row,column(gi,gj-1,gk),
              fac*c(linearSolver::DYMF,k,j,i)+c(linearSolver::DYMS,k,j,i));
          add(row,column(gi,gj+1,gk),
              fac*c(linearSolver::DYPF,k,j,i)+c(linearSolver::DYPS,k,j,i));
          add(row,column(gi,gj,gk-1),
              fac*c(linearSolver::DZMF,k,j,i)+c(linearSolver::DZMS,k,j,i));
          add(row,column(gi,gj,gk+1),
              fac*c(linearSolver::DZPF,k,j,i)+c(linearSolver::DZPS,k,j,i));
        }
  }
#ifdef NRFLD_LIS_MPI
  const int local_insert_failed = err != LIS_SUCCESS;
  int any_insert_failed = 0;
  MPI_Allreduce(&local_insert_failed,&any_insert_failed,1,MPI_INT,MPI_MAX,
                MPI_COMM_WORLD);
  if (any_insert_failed && !err) err = LIS_FAILS;
#endif
  if (!err) err = lis_matrix_assemble(A);
  return err;
}
#endif
