#ifndef NRFLD_GEOMETRY_HPP_
#define NRFLD_GEOMETRY_HPP_

#include <cmath>

#include "../athena.hpp"
#include "../coordinates/coordinates.hpp"
#include "../mesh/mesh.hpp"

// The Schur matrix stores diffusion coefficients in units of dx1^-2 so that
// its existing matrix-free and Lis backends share one operator.  The physical
// residual and boundary flux use the same per-face weights.
struct NRFLDGeometry {
  Real width[3];
  Real face_weight[6];
  Real drift_weight[3];

  explicit NRFLDGeometry(const MeshBlock *block) {
    width[0] = block->pcoord->dx1f(block->is);
    width[1] = block->pcoord->dx2f(block->js);
    width[2] = block->pcoord->dx3f(block->ks);
    const int cells[3] = {block->block_size.nx1,
                          block->block_size.nx2,
                          block->block_size.nx3};
    for (int axis = 0; axis < 3; ++axis) {
      drift_weight[axis] = cells[axis] > 1 ? width[0]/width[axis] : 0.0;
      face_weight[2*axis] = face_weight[2*axis+1] =
          drift_weight[axis]*drift_weight[axis];
    }
  }

  Real BoundaryFluxInX1Units(int face, Real flux) const {
    return -flux*width[0]*drift_weight[face/2];
  }
};

#endif  // NRFLD_GEOMETRY_HPP_
