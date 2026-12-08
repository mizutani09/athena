#!/usr/bin/env python3
"""Reconstruct cell-centered vertical flux profiles from saved WOR-212 HDF."""
import argparse
import csv
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FSUN = 6.3e10
C_LIGHT = 2.99792458e10
RHO_UNIT = 1.0e-7
EGAS_UNIT = 5.0e5
LENGTH_UNIT = 5.0e7
TIME_UNIT = 22.360679774997898
VEL_UNIT = LENGTH_UNIT/TIME_UNIT
GRAVITY = 2.74e4


def dense(path, key):
    with h5py.File(path) as h:
        raw = h[key][...]
        locations = h["LogicalLocations"][:]
        root = h.attrs["RootGridSize"][:]
        levels = h["Levels"][:]
        if np.any(levels != levels[0]):
            raise RuntimeError("requires uniform mesh")
        nx, ny, nz = (int(v)*2**int(levels[0]) for v in root)
        bz, by, bx = raw.shape[-3:]
        result = np.empty((raw.shape[0], nz, ny, nx), dtype=raw.dtype)
        for block, (ix, iy, iz) in enumerate(locations):
            result[:, iz*bz:(iz+1)*bz, iy*by:(iy+1)*by,
                   ix*bx:(ix+1)*bx] = raw[:, block]
        bounds = [h.attrs[f"RootGridX{i}"][:2] for i in (1, 2, 3)]
        coords = [b[0] + (np.arange(n)+.5)*(b[1]-b[0])/n
                  for b, n in zip(bounds, (nx, ny, nz))]
        return result, coords, float(h.attrs["Time"])


def interp2(xaxis, yaxis, data, x, y):
    ix = np.clip(np.searchsorted(xaxis, x)-1, 0, len(xaxis)-2)
    iy = np.clip(np.searchsorted(yaxis, y)-1, 0, len(yaxis)-2)
    fx = (x-xaxis[ix])/(xaxis[ix+1]-xaxis[ix])
    fy = (y-yaxis[iy])/(yaxis[iy+1]-yaxis[iy])
    return ((1-fx)*(1-fy)*data[ix, iy] + fx*(1-fy)*data[ix+1, iy]
            + (1-fx)*fy*data[ix, iy+1] + fx*fy*data[ix+1, iy+1])


def profiles(prim_path, uov_path, opacity_path, strat_path):
    prim, xyz, t = dense(prim_path, "prim")
    uov, xyz2, t2 = dense(uov_path, "user_out_var")
    if abs(t-t2)>1e-5 or any(not np.array_equal(x,y)
                             for x,y in zip(xyz,xyz2)):
        raise RuntimeError("unmatched HDF pair")
    with h5py.File(opacity_path) as h:
        logrho = h["axes/log10_density"][:]
        logtemp = h["axes/log10_temperature"][:]
        logkappa = h["kappa/log10_rosseland"][:]
    z = xyz[2]
    dz = (z[1]-z[0])*LENGTH_UNIT
    rows = []
    for k, height in enumerate(z):
        rho = prim[0,k].astype(float)*RHO_UNIT
        pressure = prim[1,k].astype(float)*EGAS_UNIT
        vx,vy,vz = (prim[j,k].astype(float)*VEL_UNIT for j in (2,3,4))
        eint, erad, temp = (uov[j,k].astype(float) for j in (0,1,2))
        if np.min(rho)<=0 or np.min(pressure)<=0 or np.min(eint)<=0 or np.min(erad)<=0:
            raise RuntimeError("nonpositive snapshot state")
        mass_flux = rho*vz
        specific_h = (eint+pressure)/rho
        hbar = np.mean(eint+pressure)/np.mean(rho)
        enthalpy = float(np.mean(mass_flux*specific_h))
        convective = float(np.mean(mass_flux*(specific_h-hbar)))
        kinetic = float(np.mean(.5*rho*(vx*vx+vy*vy+vz*vz)*vz))
        gravity = float(np.mean(mass_flux*GRAVITY*height*LENGTH_UNIT))
        kappa = 10**interp2(logrho,logtemp,logkappa,
                            np.log10(rho),np.log10(temp))
        sigma = kappa*rho
        dx=(xyz[0][1]-xyz[0][0])*LENGTH_UNIT
        dy=(xyz[1][1]-xyz[1][0])*LENGTH_UNIT
        gx=(np.roll(erad,-1,axis=1)-np.roll(erad,1,axis=1))/(2*dx)
        gy=(np.roll(erad,-1,axis=0)-np.roll(erad,1,axis=0))/(2*dy)
        em=uov[1,max(0,k-1)].astype(float)
        ep=uov[1,min(len(z)-1,k+1)].astype(float)
        gz=(ep-em)/((2 if 0<k<len(z)-1 else 1)*dz)
        r=np.sqrt(gx*gx+gy*gy+gz*gz)/(sigma*erad)
        lam=(2+r)/(6+3*r+r*r)
        large=r>1
        inv=np.divide(1,r,out=np.zeros_like(r),where=r>0)
        lam[large]=(inv[large]+2*inv[large]**2)/(1+3*inv[large]+6*inv[large]**2)
        radiative=float(np.mean(-C_LIGHT*lam*gz/sigma))
        rows.append([height*.5, np.mean(temp), np.mean(rho),
                     radiative/FSUN, enthalpy/FSUN, convective/FSUN,
                     kinetic/FSUN, gravity/FSUN])
    strat=np.load(strat_path)
    if len(strat["z_Mm"])!=len(rows):
        raise RuntimeError("stratification/profile length differs")
    for row,tau in zip(rows,strat["mean_tau"]):
        row.insert(3,float(tau))
    return t, rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--snapshot-dir",type=Path,required=True)
    p.add_argument("--profile-dir",type=Path,required=True)
    p.add_argument("--opacity",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    sources={
      "adopted96":("wor91_nata_material96_long_344177.prim_full.00664.athdf",
                    "wor91_nata_material96_long_344177.uov_full.00664.athdf",
                    "adopted96_t90000.npz"),
      "extended96":("wor212_extended96_continue_358348.prim_full.00017.athdf",
                    "wor212_extended96_continue_358348.uov_full.00017.athdf",
                    "extended96_t94000.npz"),
      "adopted48":("wor91_material48_long_344424.prim_full.00678.athdf",
                    "wor91_material48_long_344424.uov_full.00678.athdf",
                    "adopted48_t97000.npz"),
      "extended48":("wor212_extended48_continue_358299.prim_full.00002.athdf",
                    "wor212_extended48_continue_358299.uov_full.00002.athdf",
                    "extended48_t97500.npz")}
    fig,axes=plt.subplots(2,2,figsize=(8.7,7.0),sharex=True)
    for ax,(name,(prim,uov,strat)) in zip(axes.flat,sources.items()):
        t,rows=profiles(a.snapshot_dir/prim,a.snapshot_dir/uov,
                        a.opacity,a.profile_dir/strat)
        with (a.out/f"{name}_vertical_profiles.csv").open("w",newline="") as f:
            writer=csv.writer(f, lineterminator="\n")
            writer.writerow(("z_Mm","mean_T_K","mean_rho_g_cm3","mean_tau_R",
                             "reconstructed_Frad_over_Fsun","cell_enthalpy_over_Fsun",
                             "convective_enthalpy_over_Fsun","cell_kinetic_over_Fsun",
                             "cell_gravity_over_Fsun"))
            writer.writerows(rows)
        data=np.asarray(rows)
        for col,label in ((4,"radiative (reconstructed)"),
                          (6,"convective enthalpy"),(7,"kinetic"),
                          (8,"gravity")):
            ax.plot(data[:,col],data[:,0],lw=1,label=label)
        ax.axvline(0,color="gray",lw=.5)
        ax.set_xlabel("flux / $F_\\odot$")
        ax.set_title(f"{name}, t={t:.0f}")
        ax.grid(alpha=.2)
    axes[0,0].set_ylabel("z (Mm)")
    axes[1,0].set_ylabel("z (Mm)")
    axes[0,1].legend(frameon=False,fontsize=6)
    fig.tight_layout()
    fig.savefig(a.out/"convection_vertical_flux_profiles.pdf")


if __name__=="__main__":main()
