#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "../../../src/nr_multigrid/wor240_mixed_face.hpp"

struct Case { Real pl, pr, rl, rr, expected[3]; };

int main() {
  const Case cases[] = {
      {2, 2, 1, 1, {2, 2, 2}},
      {1, 9, 1, 9, {25.0/9.0, 1, 1}},
      {1, 9, 0.5, 4.5, {15.0/4.0, 27.0/20.0, 2}},
      {2, 6, 1, 9, {20.0/9.0, 5.0/3.0, 4.0/3.0}}};
  std::puts("case,scheme,ratio,expected,drift,face_term,fd_left,fd_right,analytic_left,analytic_right,reverse_error,velocity_odd_error,zero_velocity,zero_gradient");
  for (int n=0; n<4; ++n) {
    const Case &c=cases[n];
    const Real rf=RadFLD::FaceOpacity(c.rl,c.rr,1.0);
    const auto closure=RadFLD::EvaluateClosure(1.0,rf,2.5,true);
    if (!closure.valid) return 2;
    const Real ratio=RadFLD::Wor240FaceRatio(c.pl,c.pr,c.rl,c.rr,1.0);
    auto drift_at=[&](Real pl, Real pr, Real rl, Real rr, Real vl, Real vr) {
      return RadFLD::Wor240MixedDriftFace(closure,pl,pr,rl,rr,1.0,vl,vr);
    };
    const Real drift=drift_at(c.pl,c.pr,c.rl,c.rr,0.7,0.7);
    const Real h=1e-6, el=2.0, er=3.0;
    auto term=[&](Real l,Real r) {return drift*(r-l);};
    const Real dl=(term(el+h,er)-term(el-h,er))/(2*h);
    const Real dr=(term(el,er+h)-term(el,er-h))/(2*h);
    const Real rev=drift_at(c.pr,c.pl,c.rr,c.rl,0.7,0.7)-drift;
    const Real odd=drift_at(c.pl,c.pr,c.rl,c.rr,-0.7,-0.7)+drift;
    const Real zero_v=drift_at(c.pl,c.pr,c.rl,c.rr,0,0);
    std::printf("%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                n+1,WOR240_MIXED_FACE_SCHEME,ratio,c.expected[WOR240_MIXED_FACE_SCHEME],
                drift,term(el,er),dl,dr,-drift,drift,rev,odd,zero_v,term(el,el));
    if (std::abs(ratio-c.expected[WOR240_MIXED_FACE_SCHEME])>1e-12
        || std::abs(dl+drift)>1e-9 || std::abs(dr-drift)>1e-9
        || std::abs(rev)>1e-12 || std::abs(odd)>1e-12 || zero_v!=0
        || term(el,el)!=0) return 3;
  }
  return 0;
}
