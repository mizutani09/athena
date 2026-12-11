#!/usr/bin/env python3
"""Independent Appendix-B 8-variable Fourier matrix (physical CGS units).

Ordering: (drho/rho, dvx/c0, dvy/c0, dvz/c0,
           dBy/B0, dBz/B0, dp/p, dE/E).
The magnetic field in the equations is B(G)/sqrt(4*pi).
Time eigenvalue s=-i*omega; right-going modes have Im(s)<0.
"""
import csv
from pathlib import Path
import numpy as np
from scipy.linalg import eig

HERE=Path(__file__).resolve().parent
C=2.99792458e10
GAMMA=5/3
RHO=3.216e-9
BX_G=BZ_G=330.14
BX=BX_G/np.sqrt(4*np.pi)
BZ=BZ_G/np.sqrt(4*np.pi)
BN=np.hypot(BX,BZ)
KAPPA=.4
WAVELENGTH=1e3/(KAPPA*RHO)
K=2*np.pi/WAVELENGTH
C0=1e6

def matrix(pressure, radiation):
    """Linearize Eqs. (69)-(75), equivalent to Eq. (87) at equilibrium."""
    scales=np.array([RHO,C0,C0,C0,BN,BN,pressure,radiation])
    A=np.zeros((8,8),complex)
    ir,ix,iy,iz,iby,ibz,ip,ie=range(8)
    q=1j*K
    A[ir,ix]=-q*RHO
    A[ix,ibz]=-q*BZ/RHO
    A[ix,ip]=-q/RHO
    A[ix,ie]=-q/(3*RHO)
    A[iy,iby]=q*BX/RHO
    A[iz,ibz]=q*BX/RHO
    A[iby,iy]=q*BX
    A[ibz,ix]=-q*BZ
    A[ibz,iz]=q*BX
    exchange=C*KAPPA*RHO
    # qdot=exchange*(delta E-4 E*(delta p/p-delta rho/rho))
    A[ip,ix]=-q*GAMMA*pressure
    A[ip,ir]=(GAMMA-1)*exchange*4*radiation/RHO
    A[ip,ip]=-(GAMMA-1)*exchange*4*radiation/pressure
    A[ip,ie]=(GAMMA-1)*exchange
    A[ie,ix]=-q*4*radiation/3
    A[ie,ir]=-exchange*4*radiation/RHO
    A[ie,ip]=exchange*4*radiation/pressure
    A[ie,ie]=-exchange-C*K*K/(3*KAPPA*RHO)
    return (A*scales[None,:])/scales[:,None]

PUBLISHED={
 'weak':{'fast':(2.45528e-5,-4.10666e-7),'slow':(1.01617e-5,-7.05868e-8),
         'alfven':(1.32737e-5,0.),'thermal':(0.,-2.88146e-4),'diffusion':(0.,-8.96558e1)},
 'strong':{'fast':(3.30517e-5,-3.50913e-6),'slow':(1.19404e-5,-1.27523e-7),
           'alfven':(1.32737e-5,0.),'thermal':(0.,-4.76828e-4),'diffusion':(0.,-8.36612e2)}}
STATES={'weak':(17.34e3,8.60834e3),'strong':(43.35e3,336.26331e3)}

def modes(pressure,radiation):
    A=matrix(pressure,radiation)
    eigvals,eigvecs=eig(A)
    # Positive physical frequency omega = i*s; classify by expected phase speed.
    va=K*BX/np.sqrt(RHO)
    positive=[i for i,z in enumerate(eigvals) if -z.imag>1e-8]
    positive.sort(key=lambda i:-eigvals[i].imag,reverse=True)
    # Sorted positive branches: slow, Alfven, fast.
    positive.sort(key=lambda i:-eigvals[i].imag)
    result=dict(zip(('slow','alfven','fast'),positive))
    for mode in ('slow','alfven','fast'):
        target=-eigvals[result[mode]].imag
        result['negative_'+mode]=min((i for i in range(8) if i not in positive),
            key=lambda i:abs(eigvals[i].imag-target))
    other=[i for i in range(8) if i not in positive and abs(eigvals[i].imag)<1e-7]
    other.sort(key=lambda i:abs(eigvals[i].real))
    result['thermal'],result['diffusion']=other
    return A,eigvals,eigvecs,result

def check_wor214_six_variable_equivalence(pressure,radiation):
    """Compare Appendix B's compressive block to WOR-214's e_g formulation."""
    e=pressure/(GAMMA-1);q=1j*K;exchange=C*KAPPA*RHO
    D=C/(3*KAPPA*RHO)
    old=np.zeros((6,6),complex)
    old[0,1]=-q*RHO
    old[1,3]=-q*BZ/RHO;old[1,4]=-q*(GAMMA-1)/RHO;old[1,5]=-q/(3*RHO)
    old[2,3]=q*BX/RHO
    old[3,1]=-q*BZ;old[3,2]=q*BX
    old[4,1]=-q*(e+pressure);old[4,0]=exchange*4*radiation/RHO
    old[4,4]=-exchange*4*radiation/e;old[4,5]=exchange
    old[5,1]=-q*4*radiation/3;old[5,0]=-exchange*4*radiation/RHO
    old[5,4]=exchange*4*radiation/e;old[5,5]=-exchange-D*K*K
    pressure_map=np.diag([1,1,1,1,GAMMA-1,1])
    scales=np.diag([RHO,C0,C0,BN,pressure,radiation])
    transformed=np.linalg.inv(scales)@pressure_map@old@np.linalg.inv(pressure_map)@scales
    new=matrix(pressure,radiation)[np.ix_([0,1,3,5,6,7],[0,1,3,5,6,7])]
    error=np.max(abs(transformed-new))/np.max(abs(new))
    assert error<1e-12,error
    return error

def main():
    rows=[]
    for case,(p,E) in STATES.items():
        A,w,V,idx=modes(p,E)
        check_wor214_six_variable_equivalence(p,E)
        for mode in ('negative_fast','negative_alfven','negative_slow','thermal','diffusion',
                     'slow','alfven','fast'):
            z=w[idx[mode]]; omega=1j*z
            if mode.startswith('negative_'):
                base=PUBLISHED[case][mode.removeprefix('negative_')]
                target=(-base[0],base[1])
            else:target=PUBLISHED[case][mode]
            rows.append({'case':case,'mode':mode,'omega_re':omega.real,'omega_im':omega.imag,
                         'paper_re':target[0],'paper_im':target[1],
                         'rel_error_re':(omega.real-target[0])/target[0] if target[0] else '',
                         'rel_error_im':(omega.imag-target[1])/target[1] if target[1] else ''})
        # Reorder into the six variables in the old WOR-214 matrix and check similarity.
        compressive=[0,1,3,5,6,7]
        assert np.max(abs(A[np.ix_([2,4],compressive)]))<1e-20
        assert np.max(abs(A[np.ix_(compressive,[2,4])]))<1e-20
    with (HERE/'table23_reproduction.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    for r in rows: print(r['case'],r['mode'],f"{r['omega_re']:.8e}",f"{r['omega_im']:.8e}",
                         'target',r['paper_re'],r['paper_im'])

if __name__=='__main__':main()
