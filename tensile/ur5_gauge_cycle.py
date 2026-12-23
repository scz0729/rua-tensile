"""MuJoCo, vertical specimen initially between UR5 pads. Diagnostic mesh feedback only."""
import argparse
import csv
import json
import numpy as np
import mujoco as mj
from dual_arm import _arm_dof_indices, _arm_qpos_indices, _finger_qpos_indices, HOME, X_AXIS, Y_MID, solve_arm_ik, set_gripper_clamp_force
from ground_regrasp_tensile import (make_flat_ground_model, _slerp_rot, R_FLAT_FROM_POSX,
                                    R_FLAT_FROM_NEGX_INV, gripper_pad_forces_world)
from ur5_tracking_test import servo
from ur5_transfer import OUT, PADS
from ur5_transfer_audit import volumes, centers, marks


def gauge(x):
    a,b=marks(centers(x))
    return 1000*np.linalg.norm(b-a)


def cycle(a):
    folder=OUT/a.name
    folder.mkdir(exist_ok=True)
    m,_=make_flat_ground_model(ur5=True,step=.001/a.sub)
    m.opt.impratio=a.ratio
    d=mj.MjData(m)
    empty,_=make_flat_ground_model(ur5=True,with_specimen=False)
    qi,vi,fi=_arm_qpos_indices(m),_arm_dof_indices(m),_finger_qpos_indices(m)
    q=np.tile(HOME,2)
    sides=["left","right"]
    mj.mj_fwdPosition(m,d)
    tet=m.flex_elem.reshape(-1,4)
    v0=volumes(d.flexvert_xpos,tet)
    center=np.array([X_AXIS,.535,.335])
    # Only initialize the rigid rotation and translation of the undeformed strip.
    orig=d.flexvert_xpos.copy()
    dest=(orig-[X_AXIS,Y_MID,.0016])@np.array([[1.,0,0],[0,0,1],[0,-1.,0]])+center
    d.qpos[16:]=(dest-orig).ravel()
    d.qpos[qi]=q
    d.qpos[fi]=-.00010
    mj.mj_fwdPosition(m,d)
    assert np.allclose(d.flexvert_xpos,dest)
    assert abs(gauge(dest)-25)<.001
    bottom=center+[0,0,-.065]
    top=center+[0,0,.065]
    for i,(site,rot,pos) in enumerate(zip(("left_site","right_site"),(R_FLAT_FROM_POSX,R_FLAT_FROM_NEGX_INV),(bottom,top))):
        p0=d.site(site).xpos.copy()
        r0=d.site(site).xmat.reshape(3,3).copy()
        sl=slice(i*6,i*6+6)
        for w in np.linspace(0,1,51):
            q[sl]=solve_arm_ik(empty,site,qi[sl],vi[sl],p0*(1-w)+pos*w,_slerp_rot(r0,rot,w),q[sl])
    d.qpos[qi]=q
    set_gripper_clamp_force(m,4.)
    d.ctrl[12:]=(.0029-a.gap*.001)/2
    d.ctrl[:12]=q
    mj.mj_forward(m,d)
    assert np.linalg.norm(d.site("left_site").xpos-bottom)<1e-6
    assert np.linalg.norm(d.site("right_site").xpos-top)<1e-6
    pads=[m.geom(n).id for n in PADS]
    history=[]
    log=[]
    speed=0
    delta=0.
    n=10*a.sub
    for k in range(1,100*(a.seconds+1)+1):
        t=round(k/100-1,4)
        goal=np.interp(t,[0,3,13,16],[25,27.5,27.5,25])
        actual=gauge(d.flexvert_xpos)
        if k>10 and not (a.freeze and 3<t<=13):
            delta+=np.clip((goal-actual)*a.gain,-.08,.08) if not a.open_loop else 0
        if a.open_loop:delta=(goal-25)*a.stroke/2.5
        if abs(delta)>25:break
        q1=q.copy()
        q1[6:]=solve_arm_ik(empty,"right_site",qi[6:],vi[6:],top+[0,0,delta/1000],
                             R_FLAT_FROM_NEGX_INV,q[6:])
        for j in range(n):
            servo(m,d,vi,q+(q1-q)*(j+1)/n,(q1-q)/.01)
            mj.mj_step(m,d)
            speed=max(speed,np.abs(d.qvel[vi]).max())
            if d.warning.number.any() or speed>np.pi or np.any(d.contact.geom.min(axis=1)>=0):
                raise RuntimeError((t,speed,d.warning.number))
        q=q1
        # Recompute constraint forces for exactly the state written to the trace.
        mj.mj_forward(m,d)
        x=d.flexvert_xpos
        c=centers(x)
        gap=2.9-1000*d.qpos[fi].reshape(2,2).sum(axis=1)
        ratio=volumes(x,tet)/v0
        p=[d.site(s+"_site").xpos for s in sides]
        contacts=[int(np.sum(d.contact.geom==gid)) for gid in pads]
        (lc,lf),(rc,rf)=[gripper_pad_forces_world(m,d,s) for s in sides]
        history.append(d.qpos.copy())
        log.append([t,goal,gauge(x),np.linalg.norm(c[15]-c[9])*1000,
                    1000*(p[1][2]-p[0][2]),delta,lf[2],-rf[2],(lf[2]-rf[2])/2,lc,rc,
                    *gap,ratio.min(),-1000*d.contact.dist.min(initial=0),*contacts,
                    1000*(c[2,2]-p[0][2]),1000*(c[-3,2]-p[1][2])])
        if k%100==0 or k in (1,10):
            print(t,np.round(np.array(log[-1])[2:15],4),contacts,flush=True)
        if not min(contacts) and k>5:break
    fields="t_s goal_mm gauge25_mm gauge40_mm separation_mm command_shift_mm lower_down_N upper_up_N mean_N lower_clamp_N upper_clamp_N gap_L_mm gap_R_mm min_ratio max_overlap_mm La Lb Ra Rb lower_relative_mm upper_relative_mm".split()
    with (folder/"cycle.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(fields)
        w.writerows(log)
    np.save(folder/"cycle.npy",history)
    ar=np.array(log)
    result=dict(config=vars(a),version=mj.__version__,end_s=t,max_speed_rad_s=speed,
                min_ratio=ar[:,13].min(),min_gap_mm=ar[:,11:13].min(),max_overlap_mm=ar[:,14].max(),
                warnings=d.warning.number.tolist())
    if t>=0:
        data=ar[ar[:,0]>=0]
        diff=data[:,2]-data[:,1]
        result.update(rmse_mm=float(np.mean(diff**2)**.5),peak_error_mm=np.abs(diff).max(),
                      min_pad_contacts=int(data[:,15:19].min()),relative_range_mm=np.ptp(data[:,-2:],axis=0).tolist(),
                      at_knots=[r[:9].tolist() for r in data if r[0] in [0,3,13,16]])
    print(result)
    (folder/"summary.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--gap",type=float,default=2.35)
    p.add_argument("--ratio",type=float,default=100)
    p.add_argument("--gain",type=float,default=.35)
    p.add_argument("--seconds",type=int,default=16)
    p.add_argument("--sub",type=int,default=1)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--open-loop",action="store_true")
    mode.add_argument("--freeze",action="store_true",help="freeze the carriage command during hold only")
    p.add_argument("--stroke",type=float,default=9.,help="open-loop peak travel, mm")
    cycle(p.parse_args())
