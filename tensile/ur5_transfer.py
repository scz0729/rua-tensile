"""Replay the Dec 18 sequence with independent recording, without changing legacy files."""
import argparse
import json
import numpy as np
import mujoco as mj
from ground_regrasp_tensile import GroundRegraspRunner, ROOT

OUT = ROOT / "runs/ur5/transfer"
PADS = [f"{s}_pad_{k}" for s in ("left","right") for k in "ab"]


class Trace:
    def __init__(self):
        self.states=[]
        self.obs=[]
        self.labels=[]
        self.ctrl=[]
        self.limit=[]
        self.contacts={}

    def __call__(self,r):
        d,m=r.data,r.model
        if not self.labels or self.labels[-1]!=r.stage_label:
            self.labels.append(r.stage_label)
            print(round(d.time,3), r.stage_label,flush=True)
        if not hasattr(self,"pads"):
            self.pads=[m.geom(n).id for n in PADS]
            self.floor=m.geom('flat_ground').id
        g=d.contact.geom
        for pair in g[(g>=0).all(axis=1)]:
            names=tuple(m.geom(i).name or m.body(m.geom(i).bodyid[0]).name for i in pair)
            if names not in self.contacts:self.contacts[names]=d.time
        if r.step_count%10:return
        flex=g[g.min(axis=1)<0].max(axis=1)
        self.states.append(d.qpos.copy())
        self.ctrl.append(d.ctrl.copy())
        self.limit.append(m.actuator_forcerange[-1,1])
        self.obs.append([d.time,len(self.labels)-1,*[int((flex==i).sum()) for i in self.pads],
                         int((flex==self.floor).sum()),-1000*d.contact.dist.min(initial=0),
                         np.max(abs(d.qvel[r.d_idx])),r.recording_tensile])

    def save(self,r):
        np.savez_compressed(r.out_dir/"history.npz",q=self.states,obs=self.obs,ctrl=self.ctrl,
                            limits=self.limit,labels=self.labels)
        (r.out_dir/"curve.json").write_text(json.dumps(r.tensile_log,indent=2))
        (r.out_dir/"events.json").write_text(json.dumps(dict(warnings=r.data.warning.number.tolist(),
            first_rigid_contacts={" / ".join(k):v for k,v in self.contacts.items()}),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=["ur5","ur5e"],default="ur5")
    p.add_argument("--ratio",type=float,default=5)
    a=p.parse_args()
    rec=Trace()
    suffix="" if mj.__version__=="4.0.1" else "-mj"+mj.__version__
    runner=GroundRegraspRunner(OUT/f"{a.arm}-{a.ratio:g}{suffix}",ur5=a.arm=="ur5",observer=rec,render=False)
    runner.model.opt.impratio=a.ratio
    try:
        runner.run()
    finally:
        rec.save(runner)
