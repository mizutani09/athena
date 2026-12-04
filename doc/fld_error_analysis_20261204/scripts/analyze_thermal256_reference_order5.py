#!/usr/bin/env python3
"""Separate N256 five-point initialization from order-three reference quadrature."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from fld_error_audit_20261204 import A_RAD, thermal_field  # noqa: E402
from analyze_thermal_cell_average import cell_average_reference  # noqa: E402


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial",type=Path,required=True)
    p.add_argument("--final",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows={}
    for name,path in (("initial",a.initial),("final",a.final)):
        field=thermal_field(path)
        num=field["temperature"]
        vol=field["volume"]
        rows[name]={"file":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"time_s":field["time"]}
        for order in (3,5):
            ref=cell_average_reference(path,order)
            den=np.sum(np.maximum(ref-1.,0)*vol)
            error=abs(num-ref)*vol
            equivalent=num+(field["radiation"]-A_RAD)/.05
            equivalent_error=abs(equivalent-ref)*vol
            hot=ref>50.
            rows[name][f"order{order}"]={"contrast_L1":float(np.sum(error)/den),
                                         "gas_plus_radiation_equivalent_temperature_L1":float(np.sum(equivalent_error)/den),
                                         "radiation_equivalent_temperature_L1":float(np.sum(abs(equivalent-num)*vol)/den),
                                         "hot_above50K_error_fraction":float(np.sum(error[hot])/np.sum(error)),
                                         "hot_above50K_contrast_L1_contribution":float(np.sum(error[hot])/den)}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"thermal256_reference_order5_results.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(rows,indent=2))


if __name__=="__main__":main()
