#!/usr/bin/env python3
"""Compare initial spherical-cloud gravity with the uniform-sphere interior field."""
import json
import math
import sys
import h5py
import numpy as np

G = 6.67430e-8
AU = 1.495978707e13
FOUR_PI_G_CODE = 4*math.pi*G*1e-18*AU**2/(1e-9/1e-18)


def measure(path):
    with h5py.File(path) as h:
        names = [x.decode() for x in h.attrs["VariableNames"]]
        values = h[h.attrs["DatasetNames"][0].decode()]
        root_n = int(h.attrs["RootGridSize"][0])
        max_level = int(h.attrs["MaxLevel"])
        n = root_n*2**max_level
        blocks = h["LogicalLocations"][:]
        levels = h["Levels"][:]
        phi = np.full((n,n,n), np.nan)
        rho = np.full((n,n,n), np.nan)
        coarse_phi = np.full((root_n,root_n,root_n), np.nan)
        enclosed_mass = 0.0
        coarse_xyz = -6000.0+(np.arange(root_n)+0.5)*(12000.0/root_n)
        for b in np.flatnonzero(levels == max_level):
            i,j,k = [int(v)*8 for v in blocks[b]]
            phi[k:k+8,j:j+8,i:i+8] = values[names.index("phi"), b]
            rho[k:k+8,j:j+8,i:i+8] = values[names.index("dens"), b]
        for b, loc in enumerate(blocks):
            xb = h["x1v"][b].astype(float)
            yb = h["x2v"][b].astype(float)
            zb = h["x3v"][b].astype(float)
            rb = np.sqrt(zb[:,None,None]**2+yb[None,:,None]**2+xb[None,None,:]**2)
            db = values[names.index("dens"),b].astype(float)
            enclosed_mass += float(np.sum(db[rb<=3093.75])*(xb[1]-xb[0])**3)
            if levels[b] == 0:
                i,j,k = [int(v)*8 for v in loc]
                coarse_phi[k:k+8,j:j+8,i:i+8] = values[names.index("phi"),b]
        dx = 12000.0/n
        xyz = -6000.0+(np.arange(n)+0.5)*dx
        z,y,x = np.meshgrid(xyz,xyz,xyz,indexing="ij",sparse=True)
        radius = np.sqrt(x*x+y*y+z*z)
        center = (n//2,n//2,n//2)
        rho_core = float(np.nanmean(rho[n//2-4:n//2+4,n//2-4:n//2+4,n//2-4:n//2+4]))
        dphiz,dphiy,dphix = np.gradient(phi,dx)
        gx,gy,gz = -dphix,-dphiy,-dphiz
        factor = -FOUR_PI_G_CODE*rho_core/3.0
        gnorm = abs(factor)*radius
        radial = (gx*x+gy*y+gz*z)/np.where(radius>0,radius,1)
        err = np.sqrt((gx-factor*x)**2+(gy-factor*y)**2+(gz-factor*z)**2)/gnorm
        results = {}
        for lo,hi in [(500,1000),(1000,2000),(2000,2500)]:
            select = (radius>=lo)&(radius<hi)&np.isfinite(err)&np.isfinite(radial)
            results[f"{lo}_{hi}_AU"] = dict(cells=int(np.sum(select)),
                vector_error_median=float(np.median(err[select])),
                vector_error_p95=float(np.quantile(err[select],0.95)),
                radial_force_ratio_median=float(np.median(radial[select]/(factor*radius[select]))))
        cz,cy,cx = np.meshgrid(coarse_xyz,coarse_xyz,coarse_xyz,indexing="ij",sparse=True)
        cr = np.sqrt(cx*cx+cy*cy+cz*cz)
        cgz,cgy,cgx = (-v for v in np.gradient(coarse_phi,12000.0/root_n))
        outer_factor = -FOUR_PI_G_CODE*enclosed_mass/(4*np.pi*cr**3)
        outer_norm = np.abs(outer_factor)*cr
        outer_error = np.sqrt((cgx-outer_factor*cx)**2 +
                              (cgy-outer_factor*cy)**2 +
                              (cgz-outer_factor*cz)**2)/outer_norm
        for lo,hi in [(3500,4500),(4500,5500)]:
            select = (cr>=lo)&(cr<hi)&np.isfinite(outer_error)
            results[f"{lo}_{hi}_AU"] = dict(cells=int(np.sum(select)),
                vector_error_median=float(np.median(outer_error[select])),
                vector_error_p95=float(np.quantile(outer_error[select],0.95)))
        return dict(path=path,cycle=int(h.attrs["NumCycles"]),dx_AU=dx,
                    rho_core_code=rho_core,enclosed_mass_code=enclosed_mass,
                    phi_center_code=float(phi[center]),bands=results)


print(json.dumps([measure(path) for path in sys.argv[1:]],indent=2))
