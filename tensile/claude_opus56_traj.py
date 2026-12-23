"""From-scratch dual-UR5 flat pickup -> broad-face regrasp -> optical tensile cycle.

Right arm pinches the +Y tab by its edges and lifts, left arm takes the hanging -Y tab on its
broad faces, both arms sweep the strip upright, then the right arm lets go and re-enters from -X
to clamp the lower tab on its broad faces. One uninterrupted MuJoCo state from t=0.
Only `clean_env_api` primitives are used.
"""
import json
import sys
import time
from pathlib import Path

from clean_env_api import *

OUT = Path(__file__).parent / "runs/ur5/transfer/claude_opus56_scratch"
X, FPS = X_AXIS, 25
Y_SPEC = 0.5344                 # strip mid-plane while testing
SITES, SIDES = ("left_site", "right_site"), ("left", "right")


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


R_DOWN_R = np.diag([-1., -1., 1.])
R_SIDE_L = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # approach -X, jaws close along Y
R_SIDE_R = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)   # approach +X, jaws close along Y


class Cell:
    def __init__(self):
        self.m, self.e = make_scene(impratio=1000.0, clamp_force_N=2.0)
        m = self.m
        self.d, self.ed, self.pd = mj.MjData(m), mj.MjData(self.e), mj.MjData(self.e)
        self.qi, self.vi, self.fi = arm_qpos_indices(m), arm_dof_indices(m), finger_qpos_indices(m)
        self.tet = m.flex_elem.reshape(-1, 4).copy()
        self.pad = [m.geom(n).id for n in PADS]
        self.pose = [(np.array([X, Y_MID - .068, .14]), np.eye(3)), (np.array([X, Y_MID + .068, .14]), R_DOWN_R)]
        q = np.tile(HOME, 2)
        for k in (0, 1):
            q[6*k:6*k+6] = self.ik(k, *self.pose[k], q[6*k:6*k+6])
        self.q, self.gap = q, np.array([30.9, 30.9])
        d = self.d
        d.qpos[self.qi] = q; d.ctrl[:12] = q
        d.qpos[self.fi] = d.ctrl[12:] = -.014
        mj.mj_forward(m, d)
        self.v0 = volumes(d.flexvert_xpos, self.tet).copy()
        self.minvol, self.maxspeed, self.rigid, self.floor_min = 1., 0., 0, 9.
        self.warn, self.n = 0, 0
        self.frames, self.stages, self.info = [], [], {}
        self.stage = "init"
        self.on_step = None
        self.verify = False; self.contact_ok = self.steps_verified = 0
        self.cam = self.inset = None
        self.measuring, self.fbuf, self.records = False, [], []

    def ik(self, k, p, R, q, iters=35):
        i, v = self.qi[6*k:6*k+6], self.vi[6*k:6*k+6]
        r = solve_arm_ik(self.e, SITES[k], i, v, np.asarray(p, float), R, q, iters=iters)
        self.pd.qpos[i] = r; mj.mj_kinematics(self.e, self.pd)
        err = np.linalg.norm(self.pd.site(SITES[k]).xpos - p)
        assert err < 1e-4, (self.stage, SITES[k], p, err)
        return r

    # --- stepping with hard per-step checks -------------------------------------------------
    def step(self, q, v, gap):
        m, d = self.m, self.d
        servo(m, d, self.vi, q, v)
        d.ctrl[12:] = np.repeat((2.9 - gap) / 2000., 2)
        mj.mj_step(m, d)
        self.n += 1
        ct = d.contact.geom[:d.ncon]
        if len(ct) and np.any(ct.min(axis=1) >= 0):
            self.rigid += 1
            c = ct[ct.min(axis=1) >= 0][0]
            raise RuntimeError(f"rigid contact t={d.time:.3f} {self.stage} "
                               f"{[m.body(m.geom_bodyid[g]).name for g in c]}")
        self.warn = int(d.warning.number.sum())
        self.maxspeed = max(self.maxspeed, abs(d.qvel[self.vi]).max())
        r = (volumes(d.flexvert_xpos, self.tet) / self.v0).min()
        self.minvol = min(self.minvol, r)
        if self.warn or r <= 0 or self.maxspeed > np.pi:
            raise RuntimeError(f"hard limit t={d.time:.3f} {self.stage} warn={self.warn} vol={r:.3f} v={self.maxspeed:.2f}")
        if self.verify:
            self.steps_verified += 1
            self.contact_ok += all(self.pads()) and d.flexvert_xpos[:, 2].min() > .05
        if self.measuring:
            self.fbuf.append(self.spec_wrench())
            if self.n % 40 == 0:            # 25 Hz: camera frame + joint-torque force averaged over 40 ms
                rgb, g = self.look()
                F = np.mean(self.fbuf[-40:], axis=0)
                self.records.append((d.time, g, *F)); self.inset = rgb.copy()
                self.info = dict(gauge=g, force=float(np.mean(F * FSIGN)))
        if self.n % 40 == 0:
            self.frames.append((d.time, d.qpos.astype(np.float32).copy(), self.stage, dict(self.info), self.minvol,
                                self.inset if self.measuring else None))
        if self.on_step:
            self.on_step()

    def pads(self):
        g = self.d.contact.geom[:self.d.ncon]; f = self.d.contact.flex[:self.d.ncon]
        g = set(g[(f.max(axis=1) >= 0)].max(axis=1).tolist())
        return [p in g for p in self.pad]

    def spec_wrench(self):
        self.ed.qpos[:] = 0
        return np.array(joint_loads(self.e, self.ed, self.d.qpos[:16], self.d.qfrc_actuator[self.vi], self.vi))

    # --- segments: Cartesian (L,R given as pose or callable(s)) with min-jerk timing --------
    def move(self, stage, T, L=None, R=None, gap=None, ease=True):
        self.stage = stage; self.stages.append((stage, float(self.d.time)))
        N = max(2, int(round(T * 100)))
        a = np.linspace(0, 1, N + 1)
        s = a**3 * (10 - 15*a + 6*a*a)
        if not ease:                    # constant speed with short linear speed blends at both ends
            b = .06
            v = np.minimum(1, np.minimum(a, 1 - a) / b)
            s = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2)]; s /= s[-1]
        fn = []
        for k, tgt in enumerate((L, R)):
            p0, R0 = self.pose[k]
            if tgt is None: fn.append(None)
            elif callable(tgt): fn.append(tgt)
            else:
                p1, R1 = np.asarray(tgt[0], float), (R0 if tgt[1] is None else tgt[1])
                fn.append(lambda u, p0=p0, R0=R0, p1=p1, R1=R1: ((1-u)*p0 + u*p1, slerp_rot(R0, R1, u)))
        Q = np.tile(self.q, (N + 1, 1))
        for k in (0, 1):
            if fn[k] is None: continue
            for i in range(1, N + 1):
                Q[i, 6*k:6*k+6] = self.ik(k, *fn[k](s[i]), Q[i-1, 6*k:6*k+6], 12)
            self.pose[k] = fn[k](1.)
        h = T / N
        V = np.gradient(Q, h, axis=0); V[0] = 0; V[-1] = 0
        g0, g1 = self.gap, self.gap if gap is None else np.array(gap, float)
        for i in range(int(round(T * 1000))):
            j, u = divmod((i + 1) * 1e-3 / h, 1); j = int(j)
            if j >= N: j, u = N - 1, 1.
            h00, h10, h01, h11 = 2*u**3-3*u*u+1, u**3-2*u*u+u, -2*u**3+3*u*u, u**3-u*u
            q = h00*Q[j] + h10*h*V[j] + h01*Q[j+1] + h11*h*V[j+1]
            self.step(q, (1-u)*V[j] + u*V[j+1], g0 + (g1-g0) * (i+1) / (T*1000))
        self.q, self.gap = Q[-1], g1

    def hold(self, stage, T, gap=None):
        self.move(stage, T, gap=gap)

    def look(self):
        if self.cam is None:
            self.cam = GaugeCamera(self.m, surface=0); self.cam.cam.lookat[2] = .330
        rgb = self.cam.image(self.d)
        return rgb, optical_measure(rgb, SCALE)

    def report(self):
        x = self.d.flexvert_xpos
        print(f"t={self.d.time:6.2f} {self.stage:16s} zmin={x[:,2].min():.4f} zmax={x[:,2].max():.4f} "
              f"endA={x[:10].mean(0).round(4)} endB={x[-10:].mean(0).round(4)} pads={self.pads()} "
              f"minvol={self.minvol:.3f} vmax={self.maxspeed:.2f}", flush=True)


# right gripper from the -X side: jaws close along Z (to take the lifted tab), then along Y (upright)
R_FACE_R = np.c_[[0., 0, 1], np.cross([-1., 0, 0], [0., 0, 1]), [-1., 0, 0]]
R_TOP_R = Rx(-np.pi / 2) @ R_FACE_R
R_BOT_L = R_SIDE_L
Y_END = Y_MID - .080
Y_PINCH, Y_FACE = Y_END + .042, Y_END + .0115
Z_TOP, Z_BOT = .3995, .2555
FSIGN = np.array([-1., 1.])                      # axial cell reactions: tension pulls left up, right down
TILT, TAB = np.radians(43.5), (.4946, .0535)     # droop of the lifted tab while the edges are pinched


def pickup(c, ck=lambda n: None):
    c.move("clear", .7, L=([X, .485, .09], None), R=([X, .74, .16], None), gap=[24, 30.9])
    c.move("approach", 1.5, L=([X, Y_PINCH, .05], None), R=([X - .14, .66, .13], R_FACE_R))
    c.move("descend", 1.0, L=([X, Y_PINCH, .0121], None), R=([X - .14, Y_FACE, .11], None))
    c.move("touch down", .2, L=([X, Y_PINCH, .0118], None))
    c.hold("edge pinch", .6, gap=[15.2, 30.9]); ck("pinch")
    c.move("lift end", 1.6, L=([X, Y_PINCH, .075], None), R=([X - .14, *TAB[:2]], Rx(TILT) @ R_FACE_R), gap=[15.2, 15]); ck("lift")
    c.hold("settle", .3); ck("settle")


def transfer(c, ck=lambda n: None):
    c.move("face approach", 1.0, R=([X, *TAB], None))
    c.hold("top face clamp", .5, gap=[15.2, 0]); ck("clampR")
    c.hold("release edges", .3, gap=[26, 0])
    c.move("clear up", .7, L=([X, Y_PINCH - .01, .16], None), gap=[30.9, 0]); ck("handover")
    c.move("retreat", .9, L=([X, .36, .22], None))
    c.move("raise upright", 2.6, L=([X + .16, .44, Z_BOT], R_BOT_L), R=([X, Y_SPEC, Z_TOP], R_TOP_R), gap=[12, 0]); ck("raised")
    c.hold("swing decay", .8); ck("hang")


def secure_bottom(c, ck=lambda n: None):
    c.hold("swing decay", 1.2); ck("hang2")
    c.move("bottom approach", 1.4, L=([X, .541, Z_BOT], None), gap=[24, 0]); ck("preB")
    c.hold("bottom face clamp", .8, gap=[0, 0]); ck("clampB")
    c.verify = True
    c.move("align vertical", 1.0, L=([X, Y_SPEC, Z_BOT], None)); ck("aligned")


def shift(c, stage, T, dz, ease=True):
    """symmetric stretch by dz [m] in total, keeps the gauge centred"""
    (pl, _), (pr, _) = c.pose
    c.move(stage, T, L=(pl - [0, 0, dz/2], None), R=(pr + [0, 0, dz/2], None), ease=ease)


def zero_gauge(c):
    c.measuring = True; c.log = []
    c.hold("optical zero", .3)
    gain = .19                                   # initial guess d(gauge)/d(grip span), refined online
    for i in range(8):
        g = c.records[-1][1]; c.log.append(g); print("  gauge", i, g, flush=True)
        if abs(g - 25.) <= .03: break
        dz = np.clip((25. - g) / gain, -4, 4) * 1e-3
        shift(c, "optical zero", .7, dz); c.hold("optical zero", .3)
        g2 = c.records[-1][1]
        if abs(dz) > 3e-4: gain = float(np.clip((g2 - g) / (dz * 1e3), .08, .4))
    c.gain = gain
    return c.records[-1][1]


def cycle(c, strain=.0295):
    """Constant-rate load/hold/unload: with a viscous strip a constant rate only offsets the stress,
    so the loading slope stays the elastic modulus (fit_modulus uses the first 3 s of loading)."""
    c.hold("tare", 1.2)
    c.i0 = len(c.records); c.t0 = c.d.time
    dz = strain * 25. / c.gain * 1e-3
    shift(c, "load", 3.6, dz, ease=False); c.hold("hold", 1.5)
    shift(c, "unload", 3.6, -dz, ease=False); c.hold("post", .6)
    a = np.array(c.records, float); a[:, 0] -= c.t0
    return np.c_[a[:, :2], (a[:, 2:] * FSIGN).mean(axis=1), a[:, 2:]]   # t, gauge, tension, raw cells


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    w0 = time.time(); c = Cell(); setup = time.time() - w0
    ck = lambda n: c.report()
    pickup(c, ck); transfer(c, ck); secure_bottom(c, ck)
    g0 = zero_gauge(c); rec = cycle(c); c.report()
    fit = fit_modulus(rec[rec[:, 0] > -.3][:, :3], 12., 25.)
    t = rec[:, 0]; tare = rec[(t > -.3) & (t <= 0)].mean(0); plateau = rec[(t > 4.6) & (t < 5.1)].mean(0)
    hold_kPa = (plateau[2] - tare[2]) / 12. * 1e3 / (plateau[1] / tare[1] - 1)
    ok_pads = c.contact_ok == c.steps_verified
    s = dict(protocol_completed=bool(ok_pads and abs(g0 - 25) <= .1 and "estimate_kPa" in fit and c.rigid == 0
                                     and c.warn == 0 and c.minvol > 0 and c.maxspeed <= np.pi),
             estimated_kPa=fit.get("estimate_kPa"), fit=fit, hold_secant_kPa=float(hold_kPa),
             optical_gauge_zero_mm=float(g0), peak_strain=float(np.nanmax(rec[t > 0][:, 1]) / tare[1] - 1),
             peak_tension_N=float(rec[t > 0][:, 2].max() - tare[2]),
             min_volume_ratio=float(c.minvol), max_joint_speed=float(c.maxspeed), rigid_collisions=int(c.rigid),
             warnings=int(c.warn), sim_duration_s=float(c.d.time), steps=c.n,
             broad_face_verified=bool(ok_pads), broad_face_steps=[int(c.contact_ok), int(c.steps_verified)],
             stages=c.stages)
    wall = time.time() - w0
    np.savetxt(OUT / "optical_cycle.csv", rec, delimiter=",", header="t_s,gauge_mm,tension_N,left_cell_N,right_cell_N", comments="")
    return c, s, dict(final_sim_s=wall, scene_setup_s=setup)


def render(c):
    """Replay the logged 25 Hz states of the single run; optical insets are the live camera frames."""
    import subprocess
    m, d = c.m, mj.MjData(c.m)
    e, ed = c.e, mj.MjData(c.e)
    grp = [[g for g in range(e.ngeom) if e.geom_contype[g] and e.body(e.geom_bodyid[g]).name.startswith(t)]
           for t in (("L_", "left"), ("R_", "right"))]
    r = mj.Renderer(m, 640, 640); over = camera(m); over.distance = 1.75
    close = mj.MjvCamera();  look = None; clear = 9.
    enc = subprocess.Popen([ff.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                            str(OUT / "table.mp4")], stdin=subprocess.PIPE)
    from PIL import ImageFont
    big, small = ImageFont.truetype("arial.ttf", 24), ImageFont.truetype("arial.ttf", 17)
    for t, qpos, stage, info, vol, inset in c.frames:
        d.qpos[:] = qpos; mj.mj_forward(m, d)
        ed.qpos[:] = qpos[:16]; mj.mj_forward(e, ed)
        clear = min([clear] + [mj.mj_geomDistance(e, ed, a, b, .05, None) for a in grp[0] for b in grp[1]])
        ctr = d.flexvert_xpos.mean(0)
        look = ctr if look is None else .9 * look + .1 * ctr
        up = float(np.clip((look[2] - .05) / .25, 0, 1))
        close.lookat[:] = look; close.distance = .36 - .04 * up; close.azimuth = 150 - 60 * up
        close.elevation = -12 + 7 * up
        img = Image.new("RGB", (1280, 720), (14, 18, 24))
        for i, cam in enumerate((over, close)):
            r.update_scene(d, cam); img.paste(Image.fromarray(r.render()), (640 * i, 80))
        dr = ImageDraw.Draw(img)
        dr.text((14, 8), f"t = {t:6.2f} s    {stage}", font=big, fill=(255, 255, 255))
        txt = f"min volume ratio {vol:.3f}   rigid collisions {c.rigid}"
        if info and inset is not None:
            txt += f"   optical gauge {info['gauge']:.3f} mm   cell tension {info['force']*1e3:+.1f} mN"
            im = Image.fromarray(inset); im = im.resize((120, 400))
            img.paste(im, (1150, 310)); dr.rectangle((1149, 309, 1270, 710), outline=(255, 255, 255))
            dr.text((1150, 286), "gauge camera", font=small, fill=(255, 255, 255))
        dr.text((14, 44), txt, font=small, fill=(170, 220, 255))
        dr.text((14, 90), "overview", font=small, fill=(220, 220, 220)); dr.text((654, 90), "close-up", font=small, fill=(220, 220, 220))
        enc.stdin.write(img.tobytes())
    enc.stdin.close(); assert enc.wait() == 0
    return float(clear)


if __name__ == "__main__":
    c, s, tm = run()
    print(json.dumps({k: v for k, v in s.items() if k != "stages"}, indent=1), flush=True)
    w = time.time(); s["min_arm_arm_clearance_m_25Hz"] = render(c); tm["video_render_s"] = time.time() - w
    tm["video_frames"] = len(c.frames)
    (OUT / "summary.json").write_text(json.dumps(s, indent=2))
    (OUT / "final_run_timing.json").write_text(json.dumps(tm, indent=2))
    print(tm, s["min_arm_arm_clearance_m_25Hz"])
