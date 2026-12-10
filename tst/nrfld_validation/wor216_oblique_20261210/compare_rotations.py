#!/usr/bin/env python3
"""Compare actual leaf-cell solutions after exact cubic rotations/reflections."""
from __future__ import annotations

import argparse
import csv
from itertools import permutations, product
from pathlib import Path

import h5py
import numpy as np


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)


def leaf_map(directory, finest_n, lengths):
    """Fill a (x,y,z) array, repeating a coarse cell onto its fine subcells."""
    paths = sorted(directory.glob("*.fields.*.athdf"))
    if len(paths)!=2:
        raise ValueError(f"initial/final HDF missing: {directory}")
    field = np.full(tuple(round(finest_n*l) for l in lengths),np.nan,dtype=np.float64)
    with h5py.File(paths[-1]) as h:
        names=[q.decode() if isinstance(q,bytes) else q for q in h.attrs["VariableNames"]]
        index=names.index("Er")
        for b in range(len(h["Levels"])):
            edges=[np.asarray(h[f"x{a}f"][b],dtype=float) for a in (1,2,3)]
            cell_width=edges[0][1]-edges[0][0]
            repeat=round(cell_width*finest_n)
            if repeat not in (1,2):
                raise ValueError(f"unexpected cell width: {directory} {cell_width}")
            start=[round(edge[0]*finest_n) for edge in edges]
            block=np.asarray(h["user_out_var"][index,b],dtype=float).transpose(2,1,0)
            if repeat==2:
                block=np.repeat(np.repeat(np.repeat(block,2,axis=0),2,axis=1),2,axis=2)
            slices=tuple(slice(a,a+length) for a,length in zip(start,block.shape))
            field[slices]=block
    if not np.isfinite(field).all():
        raise ValueError(f"incomplete leaf map: {directory}")
    return field


def transform(mode, lengths, normal, reference_mode, reference_lengths, reference_normal):
    """Return current->reference coordinate permutation/signs, if cubic symmetry."""
    for p in permutations(range(3)):
        if p[normal]!=reference_normal:
            continue
        for signs in product((-1,1),repeat=3):
            k=[0,0,0]
            box=[0.,0.,0.]
            for current_axis,ref_axis in enumerate(p):
                k[ref_axis]=mode[current_axis]*signs[current_axis]
                box[ref_axis]=lengths[current_axis]
            if tuple(box)!=tuple(reference_lengths):
                continue
            if tuple(k)==tuple(reference_mode) or tuple(k)==tuple(-v for v in reference_mode):
                return p,signs
    return None


def orbit_key(row):
    mode=tuple(int(row[f"mode_n{a}"]) for a in (1,2,3))
    lengths=tuple(float(row[f"length{a}"]) for a in (1,2,3))
    normal=int(row["slab_normal"])-1
    normal_component=(abs(mode[normal]),lengths[normal]) if row["kind"]!="uniform" else (-1,0.)
    return (tuple(sorted((abs(v),l) for v,l in zip(mode,lengths))),normal_component,
            row["kind"],int(row["root_n"]),int(row["meshblock_size"]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--summary",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--max-root-n",type=int,default=128)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with args.summary.open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    groups={}
    for row in rows:
        if int(row["root_n"])<=args.max_root_n:
            groups.setdefault(orbit_key(row),[]).append(row)
    pairs=[]
    summary=[]
    for key,members in sorted(groups.items()):
        if len(members)<2:
            continue
        reference=sorted(members,key=lambda r:r["run_name"])[0]
        ref_mode=tuple(int(reference[f"mode_n{a}"]) for a in (1,2,3))
        ref_lengths=tuple(float(reference[f"length{a}"]) for a in (1,2,3))
        ref_normal=int(reference["slab_normal"])-1
        n=int(reference["root_n"])
        ref_field=leaf_map(Path(reference["run_path"]),2*n,ref_lengths)
        l1=[float(r["L1"]) for r in members]
        max_diff=0.
        for current in sorted(members,key=lambda r:r["run_name"]):
            mode=tuple(int(current[f"mode_n{a}"]) for a in (1,2,3))
            lengths=tuple(float(current[f"length{a}"]) for a in (1,2,3))
            normal=int(current["slab_normal"])-1
            # The slab normal is immaterial for a uniform mesh.
            if current["kind"]=="uniform":
                candidate=None
                for cur_norm in range(3):
                    for ref_norm in range(3):
                        candidate=transform(mode,lengths,cur_norm,ref_mode,ref_lengths,ref_norm)
                        if candidate:break
                    if candidate:break
            else:
                candidate=transform(mode,lengths,normal,ref_mode,ref_lengths,ref_normal)
            if candidate is None:
                raise ValueError(f"not a rotation/reflection pair: {current['run_name']}")
            p,signs=candidate
            field=leaf_map(Path(current["run_path"]),2*n,lengths)
            for axis,sign in enumerate(signs):
                if sign<0:
                    field=np.flip(field,axis=axis)
            field=field.transpose(tuple(np.argsort(p)))
            difference=field-ref_field
            value=float(np.max(abs(difference)))
            max_diff=max(max_diff,value)
            pairs.append({"orbit":str(key),"reference":reference["run_name"],
                          "run_name":current["run_name"],"mode":str(mode),
                          "slab_normal":normal+1,"kind":current["kind"],
                          "root_n":n,"permutation_current_to_reference":str(p),
                          "coordinate_signs":str(signs),
                          "rotated_field_max_abs_difference":value,
                          "rotated_field_mean_abs_difference":float(np.mean(abs(difference))),
                          "L1_error":float(current["L1"]),
                          "L1_error_minus_reference":float(current["L1"])-float(reference["L1"])})
        summary.append({"orbit":str(key),"kind":key[2],"root_n":n,
                        "normal_mode_number":key[1],"members":len(members),
                        "max_rotated_field_difference":max_diff,
                        "L1_range":max(l1)-min(l1),
                        "mean_L1":float(np.mean(l1))})
        print(key,"members",len(members),"max difference",max_diff)
    write_csv(args.out/"rotation_pairs.csv",pairs)
    write_csv(args.out/"orbit_summary.csv",summary)


if __name__=="__main__":
    main()
