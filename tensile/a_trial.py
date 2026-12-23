"""Fixed UR5 tensile protocol. Trusted simulator sends sensor packets to a separate estimator."""
import csv,sys,subprocess,json,time,tempfile,hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
from dual_arm import _arm_dof_indices, _arm_qpos_indices, _finger_qpos_indices, HOME, X_AXIS, Y_MID, solve_arm_ik, set_gripper_clamp_force
from ground_regrasp_tensile import (make_flat_ground_model,_slerp_rot,R_FLAT_FROM_POSX,
                                    R_FLAT_FROM_NEGX_INV,gripper_pad_forces_world)
from ur5_tracking_test import servo
from ur5_transfer import PADS
from ur5_transfer_audit import volumes,centers,marks
from a_camera import GaugeCamera,W,H,SCALE

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/ur5/baseline_A'
WORKER=ROOT/'a_observer.py'
SPEC=dict(shape=[H,W],mm_per_px=SCALE,area_mm2=12.,length_mm=25.)

def setup(e,mu):
    m,_=make_flat_ground_model(ur5=True,young_pa=e*1000,pad_mu=mu,wrist_force=True)
    m.opt.impratio=100
    d=mj.MjData(m)
    empty,_=make_flat_ground_model(ur5=True,with_specimen=False)
    qi,vi,fi=_arm_qpos_indices(m),_arm_dof_indices(m),_finger_qpos_indices(m)
    q=np.tile(HOME,2)
    mj.mj_fwdPosition(m,d)
    ref=volumes(d.flexvert_xpos,m.flex_elem.reshape(-1,4))
    center=np.array([X_AXIS,.535,.335])
    orig=d.flexvert_xpos.copy()
    dest=(orig-[X_AXIS,Y_MID,.0016])@np.array([[1.,0,0],[0,0,1],[0,-1.,0]])+center
    d.qpos[16:]=(dest-orig).ravel()
    d.qpos[qi]=q
    d.qpos[fi]=-.00010
    mj.mj_fwdPosition(m,d)
    bottom=center+[0,0,-.065]
    top=center+[0,0,.065]
    for i,(site,rot,pos) in enumerate(zip(('left_site','right_site'),(R_FLAT_FROM_POSX,R_FLAT_FROM_NEGX_INV),(bottom,top))):
        p0=d.site(site).xpos.copy()
        r0=d.site(site).xmat.reshape(3,3).copy()
        sl=slice(i*6,i*6+6)
        for w in np.linspace(0,1,51):
            q[sl]=solve_arm_ik(empty,site,qi[sl],vi[sl],p0*(1-w)+pos*w,_slerp_rot(r0,rot,w),q[sl])
    d.qpos[qi]=q
    set_gripper_clamp_force(m,4.)
    d.ctrl[12:]=(.0029-.00235)/2
    d.ctrl[:12]=q
    mj.mj_forward(m,d)
    return m,d,empty,qi,vi,q,top,ref

def send(worker,msg,img=None):
    worker.stdin.write((json.dumps(msg)+'\n').encode())
    if img is not None:worker.stdin.write(img.tobytes())
    worker.stdin.flush()
    return json.loads(worker.stdout.readline())

def joint_loads(empty,x,qpos,tau,vi):
    """Quasi-static wrench from encoders and drive torques, gravity from a specimen-free arm."""
    x.qpos[:]=qpos[:16]
    mj.mj_forward(empty,x)
    jac=np.zeros((6,empty.nv))
    forces=[]
    for i,side in enumerate(('left','right')):
        mj.mj_jacSite(empty,x,jac[:3],jac[3:],empty.site(side+'_wrist_cell').id)
        ids=vi[6*i:6*i+6]
        forces.append(float(np.linalg.solve(jac[:,ids].T,tau[6*i:6*i+6]-x.qfrc_bias[ids])[2]))
    return forces

def trial(folder,e,mu,channel='torque'):
    folder.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    m,d,empty,qi,vi,q,top,ref=setup(e,mu)
    cam=GaugeCamera(m)
    hist=[]; frames=[]; rows=[]; audit=[]; drive=[]
    xarm=mj.MjData(empty)
    out=folder/'observations.csv'
    tet=m.flex_elem.reshape(-1,4)
    pads=[m.geom(n).id for n in PADS]
    def wrist(s):
        return float(d.site(s+'_wrist_cell').xmat.reshape(3,3)[2]@d.sensor(s+'_load').data)
    try:
        with tempfile.TemporaryDirectory() as tmp,subprocess.Popen(
            [sys.executable,'-I','-B','-u',str(WORKER)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=tmp) as p:
            try:
                p.stdin.write((json.dumps(SPEC)+'\n').encode())
                for k in range(1,1701):
                    t=(k-100)/100
                    shift=float(np.interp(t,[0,3,13,16],[0,9,9,0]))
                    q1=q.copy()
                    q1[6:]=solve_arm_ik(empty,'right_site',qi[6:],vi[6:],top+[0,0,shift/1000],R_FLAT_FROM_NEGX_INV,q[6:])
                    for j in range(10):
                        servo(m,d,vi,q+(q1-q)*(j+1)/10,(q1-q)/.01)
                        mj.mj_step(m,d)
                        if d.warning.number.any() or np.abs(d.qvel[vi]).max()>np.pi or (d.contact.geom.min(axis=1)>=0).any():
                            raise RuntimeError((t,d.warning.number,'solver, speed or rigid collision'))
                    q=q1
                    if k%4:continue
                    mj.mj_forward(m,d)
                    drive.append(d.actuator_force[:12].copy())
                    lower,upper=joint_loads(empty,xarm,d.qpos,drive[-1],vi) if channel=='torque' else (wrist('left'),wrist('right'))
                    img=cam.image(d)
                    reply=send(p,dict(time_s=t,lower_z_N=lower,upper_z_N=upper),img)
                    rows.append([t,shift,lower,upper,reply['optical_mm'],reply['differential_N']])
                    # Independent diagnostics below. No response from these checks enters the controller.
                    x=d.flexvert_xpos
                    a,b=marks(centers(x))
                    (_,lf),(_,rf)=[gripper_pad_forces_world(m,d,s) for s in ('left','right')]
                    contacts=min(np.sum(d.contact.geom==gid) for gid in pads)
                    audit.append([t,np.linalg.norm(a-b)*1000,(lf[2]-rf[2])/2,contacts,
                                  (volumes(x,tet)/ref).min(),-1000*d.contact.dist.min(initial=0)])
                    frames.append(img);hist.append(d.qpos.copy())
                    if k in (100,200,400,1400,1700):
                        print(folder.name,'t',t,'obs',np.round(rows[-1],5) if rows[-1][4] is not None else rows[-1],'audit',np.round(audit[-1],5),flush=True)
                result=send(p,dict(end=True))
            finally:
                p.stdin.close()
            if p.wait(timeout=10):raise RuntimeError('observer failed')
    finally:
        cam.close()
    for path,header,values in [(out,'time_s command_mm lower_z_N upper_z_N optical_mm differential_N',rows),
            (folder/'audit.csv','time_s mesh_mm contact_mean_N min_pad_contacts min_volume_ratio max_overlap_mm',audit)]:
        with path.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(values)
    np.savez_compressed(folder/'capture.npz',rgb=np.asarray(frames),qpos=np.asarray(hist),torques=np.asarray(drive))
    result.update(observer_sha256=hashlib.sha256(WORKER.read_bytes()).hexdigest(),channel=channel)
    (folder/'prediction.json').write_text(json.dumps(result,indent=2))
    # Reveal the hidden label only after the estimate has been written.
    (folder/'answer.json').write_text(json.dumps(dict(E_kPa=e,pad_mu=mu,version=mj.__version__,seconds=time.perf_counter()-start),indent=2))
    print(folder.name,result,time.perf_counter()-start,flush=True)

if __name__=='__main__':
    trial(OUT/sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),*sys.argv[4:])
