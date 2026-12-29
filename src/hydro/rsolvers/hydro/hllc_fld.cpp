//========================================================================================
//! \file hllc_fld.cpp
//! \brief HLLC solver whose wave construction includes scalar radiation pressure.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

#include "../../../athena.hpp"
#include "../../../athena_arrays.hpp"
#include "../../../eos/eos.hpp"
#include "../../../fld/fld.hpp"
#include "../../hydro.hpp"

void Hydro::RiemannSolver(const int k, const int j, const int il, const int iu,
                          const int ivx, AthenaArray<Real> &wl,
                          AthenaArray<Real> &wr, AthenaArray<Real> &flx,
                          const AthenaArray<Real> &dxw) {
  const auto wor239_start = wor239_cost_breakdown
      ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  (void)dxw;
  const int dir=ivx-IVX;
  const int ivy=IVX+(dir+1)%3, ivz=IVX+(dir+2)%3;
  FLD *pfld=pmy_block->prfld;
  const bool pressure_enabled = pfld->RiemannPressureCoupled();
  AthenaArray<Real> &radl=pfld->rad_face_l[dir];
  AthenaArray<Real> &radr=pfld->rad_face_r[dir];
  AthenaArray<Real> &radflux=pfld->u_rad_flux[dir];

  Real wli[NHYDRO],wri[NHYDRO],fi[NHYDRO],fl[NHYDRO],fr[NHYDRO];
  const Real gamma=GENERAL_EOS?std::nan(""):pmy_block->peos->GetGamma();
  const Real igm1=GENERAL_EOS?0.0:1.0/(gamma-1.0);
  int star_attempts=0, star_invalid=0, star_nonpositive=0, star_nonfinite=0;
  int transition_faces=0, transition_r001=0, transition_r01=0,
      transition_r1=0;

#pragma omp simd private(wli,wri,fi,fl,fr) \
    reduction(+:star_attempts,star_invalid,star_nonpositive,star_nonfinite, \
                transition_faces,transition_r001,transition_r01,transition_r1)
  for (int i=il; i<=iu; ++i) {
    wli[IDN]=wl(IDN,i); wli[IVX]=wl(ivx,i); wli[IVY]=wl(ivy,i);
    wli[IVZ]=wl(ivz,i); wli[IPR]=wl(IPR,i);
    wri[IDN]=wr(IDN,i); wri[IVX]=wr(ivx,i); wri[IVY]=wr(ivy,i);
    wri[IVZ]=wr(ivz,i); wri[IPR]=wr(IPR,i);

    // Do not give the artificial density-floor atmosphere radiation inertia
    // in the Riemann problem.  The same opt-in threshold is used by the
    // explicit matching force, so pressure construction and source removal
    // remain paired on every active face.
    const bool coupled = pressure_enabled
        && pfld->RadiationForceActiveAtDensity(
            wli[IDN], pmy_block->peos->GetDensityFloor())
        && pfld->RadiationForceActiveAtDensity(
            wri[IDN], pmy_block->peos->GetDensityFloor());

    const Real erl=std::max(radl(RadFLD::ERAD,k,j,i),TINY_NUMBER);
    const Real err=std::max(radr(RadFLD::ERAD,k,j,i),TINY_NUMBER);
    const Real laml=std::max(radl(RadFLD::LAMBDA,k,j,i),0.0);
    const Real lamr=std::max(radr(RadFLD::LAMBDA,k,j,i),0.0);
    const Real arl=std::max(radl(RadFLD::ARAD,k,j,i),0.0);
    const Real arr=std::max(radr(RadFLD::ARAD,k,j,i),0.0);
    const Real prl=coupled?laml*erl:0.0;
    const Real prr=coupled?lamr*err:0.0;
    const Real ptl=wli[IPR]+prl, ptr=wri[IPR]+prr;

    const Real eil=GENERAL_EOS?pmy_block->peos->EgasFromRhoP(wli[IDN],wli[IPR])
                              :wli[IPR]*igm1;
    const Real eir=GENERAL_EOS?pmy_block->peos->EgasFromRhoP(wri[IDN],wri[IPR])
                              :wri[IPR]*igm1;
    const Real kel=0.5*wli[IDN]*(SQR(wli[IVX])+SQR(wli[IVY])+SQR(wli[IVZ]));
    const Real ker=0.5*wri[IDN]*(SQR(wri[IVX])+SQR(wri[IVY])+SQR(wri[IVZ]));
    const Real egl=eil+kel, egr=eir+ker;
    // E_r is included only to split the resulting total-energy flux.  No
    // independent radiation star state is constructed.
    const Real etl=egl+(coupled?erl:0.0), etr=egr+(coupled?err:0.0);

    const Real cgl=pmy_block->peos->SoundSpeed(wli);
    const Real cgr=pmy_block->peos->SoundSpeed(wri);
    const Real cl=std::sqrt(SQR(cgl)+(coupled?laml*RadFLD::RadiationWaveFactor(
        pfld->radiation_star_mode,laml,arl)*erl/wli[IDN]:0.0));
    const Real cr=std::sqrt(SQR(cgr)+(coupled?lamr*RadFLD::RadiationWaveFactor(
        pfld->radiation_star_mode,lamr,arr)*err/wri[IDN]:0.0));
    const Real rhoa=0.5*(wli[IDN]+wri[IDN]), ca=0.5*(cl+cr);
    const Real pmid=0.5*(ptl+ptr+(wli[IVX]-wri[IVX])*rhoa*ca);
    const Real umid=0.5*(wli[IVX]+wri[IVX]+(ptl-ptr)/(rhoa*ca));
    const Real rhol=wli[IDN]+(wli[IVX]-umid)*rhoa/ca;
    const Real rhor=wri[IDN]+(umid-wri[IVX])*rhoa/ca;

    Real ql,qr;
    if (GENERAL_EOS) {
      const Real gl=pmy_block->peos->AsqFromRhoP(rhol,wli[IPR])*rhol
                    /std::max(wli[IPR],TINY_NUMBER);
      const Real gr=pmy_block->peos->AsqFromRhoP(rhor,wri[IPR])*rhor
                    /std::max(wri[IPR],TINY_NUMBER);
      ql=(pmid<=ptl)?1.0:std::sqrt(1.0+(gl+1.0)/(2.0*gl)*(pmid/ptl-1.0));
      qr=(pmid<=ptr)?1.0:std::sqrt(1.0+(gr+1.0)/(2.0*gr)*(pmid/ptr-1.0));
    } else {
      ql=(pmid<=ptl)?1.0:std::sqrt(1.0+(gamma+1.0)/(2.0*gamma)
                                      *(pmid/ptl-1.0));
      qr=(pmid<=ptr)?1.0:std::sqrt(1.0+(gamma+1.0)/(2.0*gamma)
                                      *(pmid/ptr-1.0));
    }
    const Real al=wli[IVX]-cl*ql, ar=wri[IVX]+cr*qr;
    const Real bp=ar>0.0?ar:TINY_NUMBER, bm=al<0.0?al:-TINY_NUMBER;
    const Real vlbm=wli[IVX]-bm, vrbp=wri[IVX]-bp;
    const Real ml=wli[IDN]*(wli[IVX]-al), mr=-wri[IDN]*(wri[IVX]-ar);
    const Real tl=ptl+(wli[IVX]-al)*wli[IDN]*wli[IVX];
    const Real tr=ptr+(wri[IVX]-ar)*wri[IDN]*wri[IVX];
    const Real am=(tl-tr)/(ml+mr);
    const Real cp=std::max((ml*tr+mr*tl)/(ml+mr),0.0);

    fl[IDN]=wli[IDN]*vlbm; fr[IDN]=wri[IDN]*vrbp;
    fl[IVX]=wli[IDN]*wli[IVX]*vlbm+ptl;
    fr[IVX]=wri[IDN]*wri[IVX]*vrbp+ptr;
    fl[IVY]=wli[IDN]*wli[IVY]*vlbm; fr[IVY]=wri[IDN]*wri[IVY]*vrbp;
    fl[IVZ]=wli[IDN]*wli[IVZ]*vlbm; fr[IVZ]=wri[IDN]*wri[IVZ]*vrbp;
    fl[IEN]=etl*vlbm+ptl*wli[IVX];
    fr[IEN]=etr*vrbp+ptr*wri[IVX];
    Real a,b,c;
    if (am>=0.0) {a=am/(am-bm); b=0.0; c=-bm/(am-bm);}
    else {a=0.0; b=-am/(bp-am); c=bp/(bp-am);}
    fi[IDN]=a*fl[IDN]+b*fr[IDN];
    fi[IVX]=a*fl[IVX]+b*fr[IVX]+c*cp;
    fi[IVY]=a*fl[IVY]+b*fr[IVY];
    fi[IVZ]=a*fl[IVZ]+b*fr[IVZ];
    fi[IEN]=a*fl[IEN]+b*fr[IEN]+c*cp*am;

    bool left=am>=0.0;
    Real face_velocity=am;
    const bool supersonic_left=(pfld->radiation_star_mode != 0 && al>=0.0);
    const bool supersonic_right=(pfld->radiation_star_mode != 0 && ar<=0.0);
    if (supersonic_left) {left=true; face_velocity=wli[IVX];}
    else if (supersonic_right) {left=false; face_velocity=wri[IVX];}
    Real erg=left?erl:err;
    const Real lambdag=left?laml:lamr;
    const Real ag=left?arl:arr;
    if (pfld->radiation_star_mode != 0
        && !supersonic_left && !supersonic_right) {
      ++star_attempts;
      // Use the un-clipped outer wave for the HLLC density RH ratio. bm/bp
      // above only prevent a sign error in the gas flux interpolation.
      const Real outer=left?al:ar;
      const Real velocity=left?wli[IVX]:wri[IVX];
      const Real den=outer-am;
      const Real scale=std::max({1.0,std::abs(outer),std::abs(am)});
      const Real ratio=(std::isfinite(den)
          && std::abs(den)>32.0*std::numeric_limits<Real>::epsilon()*scale)
          ? (outer-velocity)/den
          : std::numeric_limits<Real>::quiet_NaN();
      if (pfld->radiation_star_diagnostics
          && lambdag >= RadFLD::FluxLimiter(20.0,false)
          && lambdag <= RadFLD::FluxLimiter(5.0,false)) {
        ++transition_faces;
        const Real departure=std::abs(ratio-1.0);
        transition_r001+=(departure>=1.e-3);
        transition_r01+=(departure>=1.e-2);
        transition_r1+=(departure>=1.e-1);
      }
      const auto result=RadFLD::RadiationStarEnergy(
          pfld->radiation_star_mode,erg,lambdag,ag,ratio);
      erg=result.energy;
      star_invalid+=(result.reason==1);
      star_nonpositive+=(result.reason==2);
      star_nonfinite+=(result.reason==3);
    }
    const Real fer=ag*erg*face_velocity;
    radflux(k,j,i)=pfld->mixed_frame_transport ? fer : 0.0;
    pfld->rad_face_g[dir](k,j,i)=erg;
    if (coupled) {
      // Radiation pressure participated in the HLLC state construction, but
      // the returned gas momentum flux excludes it because the matching
      // -lambda grad(E_r) force is applied explicitly from Godunov faces.
      fi[IVX]-=lambdag*erg;
    }
    if (coupled) {
      fi[IEN]-=RadFLD::GasEnergyFluxCorrection(lambdag,erg,face_velocity);
    }
    flx(IDN,k,j,i)=fi[IDN]; flx(ivx,k,j,i)=fi[IVX];
    flx(ivy,k,j,i)=fi[IVY]; flx(ivz,k,j,i)=fi[IVZ];
    flx(IEN,k,j,i)=fi[IEN];
    pmy_block->phydro->vf[dir](k,j,i)=face_velocity;
  }
  pfld->radiation_star_attempts+=star_attempts;
  pfld->radiation_star_invalid_ratio+=star_invalid;
  pfld->radiation_star_nonpositive+=star_nonpositive;
  pfld->radiation_star_nonfinite+=star_nonfinite;
  pfld->radiation_star_transition_faces+=transition_faces;
  pfld->radiation_star_transition_r001+=transition_r001;
  pfld->radiation_star_transition_r01+=transition_r01;
  pfld->radiation_star_transition_r1+=transition_r1;
  if (wor239_cost_breakdown) {
    wor239_riemann_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wor239_start).count();
  }
}
