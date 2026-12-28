#include <cmath>
#include <cstdio>
#include "../../../src/nr_multigrid/wor240_mixed_face.hpp"

int main() {
  std::puts("scheme,case,closure_valid,lambda,lambda_over_R,drift_finite,drift");
  const Real p[3][2]={{0,0},{1,2},{0,2}};
  const Real r[3][2]={{0,0},{0,1},{0,1}};
  for(int i=0;i<3;++i) {
    const Real rf=RadFLD::FaceOpacity(r[i][0],r[i][1],1.0);
    const auto closure=RadFLD::EvaluateClosure(1.0,rf,2.5,false);
    const Real d=RadFLD::Wor240MixedDriftFace(closure,p[i][0],p[i][1],
                                               r[i][0],r[i][1],1.0,.7,.7);
    std::printf("%d,%d,%d,%.17g,%.17g,%d,%.17g\n",WOR240_MIXED_FACE_SCHEME,
                i,closure.valid,closure.lambda,closure.lambda_over_opacity,
                std::isfinite(d),d);
  }
}
