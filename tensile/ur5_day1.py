"""Offline commissioning. No hardware interface or network access."""
from pathlib import Path
import json
import csv
import hashlib
import math
import time
import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ground_regrasp_tensile import make_flat_ground_model
from dual_arm import HOME, _arm_qpos_indices, _arm_dof_indices, _finger_qpos_indices
from ur5_model import config, JOINTS, VENDOR

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/ur5/20261221"
LEGACY = OUT / "legacy"
VIDEOS = [LEGACY / "runs" / n / "replay.mp4" for n in ("ground_regrasp_tensile","qwen4_zero_hint_strict")]
POSES = np.deg2rad([[-90,-90,90,-90,-90,0],[-99,-85,100,-102,-84,12],[-80,-103,99,-90,-98,-16]])
SIDES = ("left","right")


def dh(q, right):
    # Independent nominal UR5 DH (metres). World-from-controller-base, then tool0.
    T = np.eye(4)
    if right:
        T[:3,:3] = np.diag([-1,-1,1])
        T[:3,3] = [-.268,1.124,0]
    for theta, a, d, twist in zip(q, [0,-.425,-.39225,0,0,0], [.089159,0,0,.10915,.09465,.0823], [1,0,0,1,-1,0]):
        c,s = np.cos(theta),np.sin(theta)
        C,S = int(twist==0),twist
        T = T @ [[c,-s*C,s*S,a*c],[s,c*C,-c*S,a*s],[0,S,C,d],[0,0,0,1]]
    return T


def reset(m):
    d = mj.MjData(m)
    d.qpos[_arm_qpos_indices(m)] = d.ctrl[:12] = np.tile(HOME,2)
    d.qpos[_finger_qpos_indices(m)] = d.ctrl[12:] = -.012
    mj.mj_forward(m,d)
    return d


def command(t):
    # Air motion only. The physics integrator advances qpos.
    i = int(t/1.5) % 3
    w = (1 - math.cos(math.pi*(t/1.5 % 1))) / 2
    return (1-w)*POSES[i]+w*POSES[(i+1)%3]


class Bench:
    def __init__(self, step=.001):
        self.m, self.meta = make_flat_ground_model(ur5=True, step=step)
        self.old,_ = make_flat_ground_model(ur5=False, step=step)
        self.ref = mj.MjData(self.old)
        self.q = _arm_qpos_indices(self.m)
        self.v = _arm_dof_indices(self.m)
        self.ground = self.m.geom("flat_ground").id
        self.limits = config("joint_limits")["joint_limits"]
        self.speed_limit = np.tile([self.limits[j+"_joint"]["max_velocity"] for j in JOINTS],2)
        assert self.m.nq == self.old.nq and self.q == _arm_qpos_indices(self.old)
        assert [self.m.joint(i).name for i in range(self.m.njnt)] == [self.old.joint(i).name for i in range(self.old.njnt)]
        self.reset()

    def reset(self):
        self.d = reset(self.m)
        self.max_speed = np.zeros(12)
        self.sync()

    def sync(self):
        # Old arm is a kinematic overlay with identical joint and flex coordinates.
        self.ref.qpos[:] = self.d.qpos
        self.ref.time = self.d.time
        mj.mj_fwdPosition(self.old,self.ref)

    def advance(self,n):
        m,d = self.m,self.d
        for _ in range(n):
            target = command(d.time)
            d.ctrl[:6] = d.ctrl[6:12] = target
            mj.mj_step(m,d)
            np.maximum(self.max_speed,abs(d.qvel[self.v]),out=self.max_speed)
            if (self.max_speed>self.speed_limit).any():
                raise RuntimeError(f"Joint speed limit exceeded at {d.time:.4f} s")
            contacts=d.contact.geom
            if ((contacts.min(axis=1)!=-1)|(contacts.max(axis=1)!=self.ground)).any():
                raise RuntimeError(f"Unexpected contact at {d.time:.4f} s")
            if d.warning.number.any() or not np.isfinite(d.qpos).all():
                raise RuntimeError(f"MuJoCo t={d.time:.4f} warnings={d.warning.number}")
        mj.mj_fwdPosition(m,d)
        self.sync()


def camera(m):
    c=mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m,c)
    c.lookat[:]=[-.13,.562,.255]
    c.distance,c.azimuth,c.elevation=1.85,160,-24
    return c


def render_pair(b, camera, renderers):
    frames=[]
    for ren,data in zip(renderers,[b.d,b.ref]):
        ren.update_scene(data,camera=camera)
        frames.append(Image.fromarray(ren.render()))
    return frames


def regression():
    hashes=json.loads((LEGACY/'sha256.json').read_text())
    for name,digest in hashes.items():
        assert hashlib.sha256((LEGACY/name).read_bytes()).hexdigest()==digest, name
        if name.startswith("runs/"):
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    curve=json.loads((VIDEOS[0].parent/"tensile_curve.json").read_text())
    q=json.loads((VIDEOS[1].parent/"trace.json").read_text(encoding="utf8"))
    assert len(curve)==170 and np.allclose(np.diff([r['t'] for r in curve]),.02)
    assert np.isfinite([[r[k] for k in ('t','force_N','gauge_mm','crosshead_mm')] for r in curve]).all()
    logs=[c['result']['telemetry'] for turn in q['trace'] for c in turn['calls']]
    ts=np.array([row['time_s'] for row in logs])
    assert np.isfinite(ts).all() and (np.diff(ts)>=0).all()
    dual=next(r for r in logs if r['left_flat_face_clamped_OK'] and r['right_flat_face_clamped_OK'])
    lift=next(r for r in logs if r['specimen_z_range_m'][0]>=.02)
    pk=max(curve,key=lambda r:r['force_N'])
    assert abs(pk['force_N']-1.342654)<1e-5 and not q['summary']['verified_success']
    events=[[curve[0]['t'],pk['t'],curve[-1]['t']],[dual['time_s'],lift['time_s'],ts[-1]]]
    thumbs=Image.new("RGB",(1280,900),"#10202d")
    draw=ImageDraw.Draw(thumbs)
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",17)
    labels=[["首条拉伸记录","力峰","末帧"],["首次观测到双端夹持","首次观测到离地 ≥20 mm","末帧"]]
    for j,path in enumerate(VIDEOS):
        frames=ff.read_frames(str(path))
        meta=next(frames)
        assert meta['fps']==25 and meta['size']==(1280,540)
        targets=[round(t*25) for t in events[j]]
        for count,pixels in enumerate(frames,1):
            if count in targets:
                i=targets.index(count)
                x,y=j*640,i*300
                thumbs.paste(Image.frombytes('RGB',meta['size'],pixels).resize((640,270)),(x,y+30))
                label=['脚本','Qwen'][j]
                draw.text((x+10,y+2),f"UR5e  /  {label}    {labels[j][i]} {events[j][i]:.2f} s    相邻帧 {count/25:.2f} s",font=font)
        assert count==targets[-1]
    thumbs.save(OUT/'legacy_events.png')
    return dict(files=len(hashes),script_peak_N=pk["force_N"],script_last_N=curve[-1]["force_N"],
                qwen_peak_pct=logs[-1]["valid_flat_face_peak_strain_pct"],qwen_verified=False,
                qwen_duplicate_telemetry_times=int(sum(np.diff(ts)==0)),events_s=events)


def qualify(b):
    m=b.m
    limits=b.limits
    assert m.nu==16 and m.nflex==1 and m.nflexvert==250
    results=[]
    for arm,prefix in enumerate(["L_","R_"]):
        ids=[]
        for i,name in enumerate(JOINTS):
            joint=m.joint(prefix+name+'_joint')
            lim=limits[name+'_joint']
            assert joint.type[0]==mj.mjtJoint.mjJNT_HINGE
            assert joint.limited[0] and m.actuator_ctrllimited[arm*6+i] and m.actuator_forcelimited[arm*6+i]
            assert m.actuator_trnid[arm*6+i,0]==joint.id
            assert np.allclose(joint.range,[lim['min_position'],lim['max_position']])
            assert np.allclose(m.actuator_ctrlrange[arm*6+i],joint.range)
            assert np.allclose(m.actuator_forcerange[arm*6+i],np.array([-1,1])*lim['max_effort'])
            ids.append(int(joint.dofadr[0]))
        base=b.d.body(prefix+"base")
        assert np.allclose(base.xpos,[-.268,1.124,0] if arm else [0,0,0])
        assert np.allclose(base.xmat.reshape(3,3),np.diag([-1,-1,1]) if arm else np.eye(3))
        for number,q in enumerate(POSES,1):
            b.d.qpos[b.q]=np.tile(q,2)
            mj.mj_fwdPosition(m,b.d)
            b.sync()
            tcp=SIDES[arm]+"_site"
            J=np.zeros((6,m.nv))
            mj.mj_jacSite(m,b.d,J[:3],J[3:],m.site(tcp).id)
            sv=np.linalg.svd(J[:,ids],compute_uv=False)
            assert sv[-1] > .01
            T=dh(q,arm)
            row=dict(arm=SIDES[arm],pose=number,joints_deg=np.rad2deg(q).round(6).tolist(),jac_min=float(sv[-1]))
            for key,site,offset in [('tool0',prefix+"attachment_site",np.eye(4)),('tcp',tcp,np.diag([1.,-1.,-1.,1.]))]:
                if key=='tcp':
                    offset[2,3]=.128
                ref=T@offset
                actual=b.d.site(site)
                dp=1000*(actual.xpos-ref[:3,3])
                R=actual.xmat.reshape(3,3).T@ref[:3,:3]
                angle=math.degrees(math.atan2(np.linalg.norm(R-R.T)/2**1.5,(np.trace(R)-1)/2))
                row[key]=dict(xyz_mm=(actual.xpos*1000).tolist(),delta_mm=dp.tolist(),
                              error_mm=float(np.linalg.norm(dp)),error_deg=angle)
                assert np.linalg.norm(dp)<1e-3 and angle<1e-4, row
            row["ur5e_tcp_mm"]=(1000*b.ref.site(tcp).xpos).tolist()
            results.append(row)
    b.reset()
    return results


def tracking():
    """Compare each TCP with the last command applied in that integration step."""
    a = np.loadtxt(OUT/"trace.csv", delimiter=",", skiprows=1)
    assert a.shape == (450,32) and np.allclose(a[:,0], np.arange(1,451)*.01)
    assert np.isfinite(a).all() and np.min(a[:,-1]) > 0
    errors = []
    for i in range(2):
        goals = np.array([(dh(q,i) @ [0,0,.128,1])[:3]*1000
                          for q in a[:,13+i*6:19+i*6]])
        errors.append(np.linalg.norm(a[:,25+i*3:28+i*3]-goals,axis=1))
    np.savetxt(OUT/"tracking.csv", np.column_stack((a[:,0],*errors)), delimiter=",",
               fmt="%.6f", header="t_s,left_error_mm,right_error_mm",comments="")
    return {side:dict(peak_mm=float(e.max()), peak_s=float(a[e.argmax(),0]),
                      at_1p5_3_4p5_s_mm=e[149::150].tolist())
            for side,e in zip(SIDES,errors)}


def main():
    info=dict(version=mj.__version__,source=(VENDOR/'SOURCE.txt').read_text().strip(),legacy=regression())
    b=Bench()
    info['poses']=qualify(b)
    print('pose tests',len(info['poses']),flush=True)
    m=b.m
    with mj.Renderer(m,500,660) as a, mj.Renderer(b.old,500,660) as c:
        frames=render_pair(b,camera(m),[a,c])
        image=Image.new('RGB',(1320,500))
        for i,im in enumerate(frames):image.paste(im,(660*i,0))
        image.save(OUT/'models.png')
    start=time.perf_counter()
    trace=[]
    for _ in range(450):
        b.advance(10)
        trace.append([round(b.d.time,5),*b.d.qpos[b.q],*b.d.ctrl[:12],
                      *(x*1000 for side in SIDES for x in b.d.site(side+"_site").xpos),b.d.ncon])
    assert abs(b.d.time-4.5)<1e-8 and np.isfinite(trace).all()
    with (OUT/"trace.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["t_s"]+[f"{key}_{s}_{j}_rad" for key in ("actual","target") for s in SIDES for j in JOINTS]
                        +[f"{s}_tcp_{a}_mm" for s in SIDES for a in "xyz"]+["ground_contacts"])
        writer.writerows(trace)
    info["limits"]=b.limits
    info["tracking"]=tracking()
    info['motion']=dict(step_s=m.opt.timestep,iterations=m.opt.iterations,sim_s=b.d.time,
                        peak_speed_rad_s=b.max_speed.tolist(),warnings=b.d.warning.number.tolist(),
                        unexpected_contacts=0,
                        wall_s=time.perf_counter()-start)
    print(info['motion'],flush=True)
    b.reset()
    assert b.d.time==0 and np.allclose(b.d.qpos[b.q],np.tile(HOME,2))
    b.advance(1)
    assert b.d.time==m.opt.timestep
    info["reset_and_single_step"]=True
    (OUT/'check.json').write_text(json.dumps(info,indent=2),encoding='utf8')


if __name__=="__main__":
    main()
