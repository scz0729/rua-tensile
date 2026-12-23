"""Audit the recorded transfer, independently of the old summary's pass flag."""
import csv
import sys
import json
import numpy as np
import mujoco as mj
from ur5_transfer import OUT
from ground_regrasp_tensile import make_flat_ground_model
from dual_arm import _finger_qpos_indices


def centers(x):
    # Centroids of the original cross sections at pitch 160 / 24 mm.
    return x.reshape(25,10,3).mean(axis=1)


def marks(c):
    # 12.5 mm from the midpoint is 1.875 cells.
    return .875*c[10]+.125*c[11],.875*c[14]+.125*c[13]


def volumes(x,tet):
    v=x[tet]
    return np.linalg.det(v[:,1:]-v[:,:1])


def audit(folder):
    hist=np.load(folder/"history.npz")
    obs=hist["obs"]
    m,_=make_flat_ground_model(ur5=not folder.name.startswith("ur5e"))
    d=mj.MjData(m)
    mj.mj_kinematics(m,d)
    mj.mj_flex(m,d)
    tet=m.flex_elem.reshape(-1,4)
    ref=volumes(d.flexvert_xpos,tet)
    fi=_finger_qpos_indices(m)
    out=[]
    for row,q in zip(obs,hist["q"]):
        d.qpos[:]=q
        mj.mj_kinematics(m,d)
        mj.mj_flex(m,d)
        x=d.flexvert_xpos
        ratio=volumes(x,tet)/ref
        c=centers(x)
        a,b=marks(c)
        gap=2.9-1000*q[fi].reshape(2,2).sum(axis=1)
        out.append([*row,*gap,ratio.min(),(ratio<=0).sum(),x[:,2].min()*1000-.55,
                    np.linalg.norm(b-a)*1000,np.linalg.norm(c[15]-c[9])*1000])
    arr=np.asarray(out)
    assert np.allclose(np.diff(arr[:,0]),.01) and np.isfinite(arr).all()
    with (folder/"audit.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("time_s stage La Lb Ra Rb ground overlap_mm speed_rad_s loading gap_L_mm gap_R_mm min_signed_ratio inverted_elements clearance_mm gauge25_mm gauge40_mm".split())
        w.writerows(arr)
    def stats(a):
        return dict(first_s=a[0,0],last_s=a[-1,0],min_gap_mm=a[:,10:12].min(),
                    max_inversions=int(a[:,13].max()),max_overlap_mm=a[:,7].max(),
                    peak_speed=a[:,8].max(),min_clearance_mm=a[:,14].min(),
                    four_pads_fraction=np.mean((a[:,2:6]>0).all(axis=1)),
                    gauge25_start_mm=a[0,15],gauge25_end_mm=a[-1,15])
    def first(mask):
        return arr[mask,0][0] if mask.any() else None
    result=dict(whole=stats(arr),first_inversion_s=first(arr[:,13]>0),first_negative_gap_s=first(arr[:,10:12].min(axis=1)<0))
    curve=json.loads((folder/"curve.json").read_text())
    if curve:
        load=arr[arr[:,9]>0]
        result["load"]=stats(load)
        force=np.array([k["force_N"] for k in curve])
        result.update(peak_N=force.max(),end_N=force[-1],
                      gauge40_start_mm=curve[0]["gauge_mm"],gauge40_end_mm=curve[-1]["gauge_mm"])
    (folder/"audit.json").write_text(json.dumps(result,indent=2))
    print(folder.name,result)


if __name__=="__main__":
    for name in sys.argv[1:]:
        audit(OUT/name)
