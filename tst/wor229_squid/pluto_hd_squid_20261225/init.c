#include "pluto.h"
#include <math.h>

void Init(double *v, double x1, double x2, double x3)
{
  const double pi = 3.1415926535897932384626433832795;
  const double s = sin(2.0*pi*x1)*sin(2.0*pi*x2)*sin(2.0*pi*x3);
  g_gamma = 5.0/3.0;
  v[RHO] = 1000.0*(1.0 + 0.05*s);
  v[VX1] = v[VX2] = v[VX3] = 0.0;
  v[PRS] = 600.0*(1.0 + 0.02*s);
}

void Analysis(const Data *d, Grid *grid) { (void)d; (void)grid; }
void UserDefBoundary(const Data *d, RBox *box, int side, Grid *grid)
{ (void)d; (void)box; (void)side; (void)grid; }
