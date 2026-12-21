# WOR-214 oblique 3D radiative MHD waves

Uniform periodic Cartesian box only. Initial cube pilots use Fourier mode
numbers (1,2,3) on a cube of side sqrt(14). Main runs use Fourier mode
numbers (1,1,1) on the rectangular box with lengths sqrt(14)/(1,2,3).
Both have the same physical wavevector 2*pi*(1,2,3)/sqrt(14) and the same
magnitude as the 1D Narechania benchmark. At matched physical cell width,
the rectangular box uses one sixth as many cells: it contains only one
period in each direction instead of 1, 2, and 3 periods respectively.
The wave-frame basis is e_k=(1,2,3)/sqrt(14), e_t=(1,1,-1)/sqrt(3),
e_A=(-5,4,-1)/sqrt(42). B0=(BX e_k+BZ e_t), where BX=BZ in the
published setup. Fast/slow perturbations lie in (e_k,e_t); Alfvén lies on e_A.
See prepare.py for the independent eigenvectors and dimensional conversion.

Face fields are initialized as exact plane-wave face averages. Their discrete
divergence vanishes to roundoff because each directional derivative times the
transverse face sinc factors equals k_i times the common 3D cell sinc factor.
The cell-centered thermodynamic and momentum perturbations are initialized as
exact linear cell averages. The nonlinear finite-amplitude terms have O(eps^2)
differences from a continuum cell average and must be checked through an
amplitude pilot.

This is a verification-only PGen; production FLD and defaults are untouched.
