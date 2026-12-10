# Mach 2 late-time check (fixed before restart extensions)

The six existing Nx=256/512 xorder=2/3/3f solutions at t=0.05 s are the
starting point. Compare all six at the **same predetermined times**:
0.050, 0.055, and 0.060 s. The extension uses each original final restart,
unchanged physics and solver tolerances, and only changes the time limit and
output frequency. A shock is registered by the midpoint of the largest
absolute adjacent density jump, as in the existing Mach 2 analysis.

For each solution, report the range of peak gas temperature relative to its
three-time median, the range of unshifted shock position in cell widths,
and the range relative to the three-time medians of shock-aligned local
Tgas L1 ([-30,80] cm) and broad Erad L1 ([-800,400] cm). Use the independent
BVP reference with conservative cell averages. A stationarity flag requires
all of: Tpeak range <=0.2%, shock position range <=1 cell, local Tgas L1
range <=5%, and broad Erad L1 range <=2%. These are practical plateau
criteria, not statistical confidence intervals. Also require positive fields,
Newton convergence, and true linear residual meeting its target.

Report every time point and every failed criterion. Do not select the time
with the lowest reference error. If one or more conditions fail, assess a
predeclared second window 0.060, 0.065, 0.070 s, subject to computation time;
do not silently call a nonstationary result steady. Existing paper figures
remain unchanged pending author decision.
