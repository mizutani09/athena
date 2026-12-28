#include <cmath>
#include <cstdio>
#include "../../../src/nr_multigrid/wor240_mixed_face.hpp"

int main() {
  Real pl,pr,rl,rr,idx,el,er,v;
  int fixed;
  while (std::scanf("%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%d",
                    &pl,&pr,&rl,&rr,&idx,&el,&er,&v,&fixed)==9) {
    const Real rf=RadFLD::FaceOpacity(rl,rr,idx);
    const Real ef=0.5*(el+er);
    const auto closure=RadFLD::EvaluateClosure(std::abs(er-el)*idx,rf,ef,fixed!=0);
    const Real ratio=RadFLD::Wor240FaceRatio(pl,pr,rl,rr,idx);
    const Real drift=RadFLD::Wor240MixedDriftFace(closure,pl,pr,rl,rr,idx,v,v);
    if (!closure.valid || !std::isfinite(ratio) || !std::isfinite(drift)) return 2;
    std::printf("%.17g,%.17g,%.17g,%.17g\n",ratio,drift,
                drift*(er-el)*idx,closure.lambda);
  }
  return 0;
}
