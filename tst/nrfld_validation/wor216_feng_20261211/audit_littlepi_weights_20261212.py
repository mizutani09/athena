#!/usr/bin/env python3
"""Exact 2D slice of the opt-in coarse-tangent face reconstruction.

This checks interpolation weights, not positivity of the evolved solution.
The 3D mixed yz term vanishes for fields uniform in z.
"""
from fractions import Fraction as Q

# Fine subface on the positive tangent side. The coarse offset in
# nrfld_face_reconstruction.hpp is +(C_plus-C_minus)/8. With the existing
# normal two-point face, the fine ghost is G=(2*C_t+F)/3.
weights={'C_minus':-Q(1,12),'C_center':Q(2,3),
         'C_plus':Q(1,12),'F':Q(1,3)}
assert sum(weights.values())==1
assert weights['C_minus']<0
values={'C_minus':Q(1),'C_center':Q(1,100),
        'C_plus':Q(1,100),'F':Q(1,100)}
ghost=sum(weights[k]*values[k] for k in weights)
assert ghost==-Q(29,400)  # -0.0725 from positive input data
print('weights',weights)
print('positive_input_example',values,'ghost',float(ghost))

# A separate one-sided coarse-plane control has positive coefficients.
# For positive y and z subfaces, C_t=(9 C+3 Cy+3 Cz+Cyz)/16.
# G=(2 C_t+F)/3. This is affine exact but not quadratic exact.
convex={'C':Q(3,8),'Cy':Q(1,8),'Cz':Q(1,8),
        'Cyz':Q(1,24),'F':Q(1,3)}
assert sum(convex.values())==1 and all(w>=0 for w in convex.values())
# The 2D slice collapses to C/2+C_y/6+F/3.
convex_2d={'C':Q(1,2),'Cy':Q(1,6),'F':Q(1,3)}
assert sum(convex_2d.values())==1 and all(w>=0 for w in convex_2d.values())
print('convex_3d_weights',convex)
print('convex_2d_weights',convex_2d)
coords={'C':(Q(-1),Q(0),Q(0)), 'Cy':(Q(-1),Q(2),Q(0)),
        'Cz':(Q(-1),Q(0),Q(2)), 'Cyz':(Q(-1),Q(2),Q(2)),
        'F':(Q(1,2),Q(1,2),Q(1,2))}
target=(Q(-1,2),Q(1,2),Q(1,2))
for dim in range(3):
    assert sum(w*coords[name][dim] for name,w in convex.items())==target[dim]
print('convex_constant_and_affine_exact',True)
