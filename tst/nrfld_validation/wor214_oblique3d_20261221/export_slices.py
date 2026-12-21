#!/usr/bin/env python3
"""Export reproducible oblique 3D density slices from raw HDF to small NPZ."""
import argparse,json
from pathlib import Path
import h5py,numpy as np

def assemble(file):
    with h5py.File(file) as f:
        grid=np.asarray(f.attrs['RootGridSize'],int)
        block=np.asarray(f.attrs['MeshBlockSize'],int)
        rho=np.empty(tuple(grid[::-1]),dtype=float)
        for b in range(int(f.attrs['NumMeshBlocks'])):
            loc=np.asarray(f['LogicalLocations'][b],int)
            i,j,k=loc*block
            rho[k:k+block[2],j:j+block[1],i:i+block[0]]=f['prim'][0,b]
        return rho,float(f.attrs['Time'])

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();setup=json.loads((a.run/'setup.json').read_text())
    ini,t0=assemble(a.run/'narechania_oblique3d.prim.00000.athdf')
    fin,t1=assemble(a.run/'narechania_oblique3d.prim.00004.athdf')
    nz,ny,nx=ini.shape;ky=ny//2;kz=nz//2
    lengths=np.asarray(setup['lengths'])
    x1=(np.arange(nx)+.5)*lengths[0]/nx
    x2=(np.arange(ny)+.5)*lengths[1]/ny
    x3=(np.arange(nz)+.5)*lengths[2]/nz
    a.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out,x1=x1,x2=x2,x3=x3,y_index=ky,z_index=kz,
                        rho_xy_initial=ini[kz],rho_xy_final=fin[kz],
                        rho_xz_initial=ini[:,ky],rho_xz_final=fin[:,ky],
                        t0=t0,t1=t1,setup=json.dumps(setup))
    print(a.out,a.out.stat().st_size)
if __name__=='__main__':main()
