"""Replay the same target with different feedforward terms. Simulation only."""
from ur5_day1 import (OUT as FIRST, command, make_flat_ground_model, mj, np, reset,
                      _arm_dof_indices, _arm_qpos_indices, dh, csv, json)

OUT = FIRST / "pickup"
OUT.mkdir(exist_ok=True)


def servo(m, d, dofs, q, v, bias=True, velocity=True):
    kp = m.actuator_gainprm[:12,0]
    kv = -m.actuator_biasprm[:12,2]
    # Position actuator has -kv*qdot. Add +kv*vref via the control input.
    u = q + ((d.qfrc_bias[dofs] if bias else 0) + (kv*v if velocity else 0)) / kp
    if np.any((u<m.actuator_ctrlrange[:12,0]) | (u>m.actuator_ctrlrange[:12,1])):
        raise RuntimeError("control limit")
    d.ctrl[:12] = u


def test():
    m,_=make_flat_ground_model(ur5=True, with_specimen=False)
    ids = _arm_dof_indices(m)
    qids = _arm_qpos_indices(m)
    step=m.opt.timestep
    results={}
    ref=np.loadtxt(FIRST/"trace.csv",delimiter=",",skiprows=1)
    for case,bias,velocity,scale in [("original",False,False,1),("half_speed",False,False,2),
                                    ("bias",True,False,1),("velocity",False,True,1),("both",True,True,1)]:
        d=reset(m)
        trace=[]
        prev=np.tile(command(0),2)
        moving=4500*scale
        for k in range(moving+2000):
            q=np.tile(command(min(k,moving)*step/scale),2)
            servo(m,d,ids,q,(q-prev)/step,bias,velocity)
            prev=q
            mj.mj_step(m,d)
            if d.ncon or d.warning.number.any(): raise RuntimeError((case,k,d.ncon))
            if (k+1)%10: continue
            mj.mj_fwdPosition(m,d)
            if case=="original" and k<moving:
                np.testing.assert_allclose(d.qpos[qids],ref[k//10,1:13],atol=1e-8,rtol=0)
            e=[]
            for i,side in enumerate(("left","right")):
                target=(dh(q[i*6:i*6+6],i)@[0,0,.128,1])[:3]
                e.append(1000*np.linalg.norm(target-d.site(side+"_site").xpos))
            trace.append([round(d.time,5),*e])
        a=np.array(trace)
        np.savetxt(OUT/(case+".csv"),a,delimiter=",",header="time_s,left_mm,right_mm",comments="")
        results[case]=dict(peak_mm=a[:moving//10,1:].max(),hold_2s_mm=a[-1,1:].max())
        print(case,results[case],flush=True)
    (OUT/"comparison.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    test()
