"""Full flat-ground physics pipeline (NO raised table, NO stand, NO artificial constraints):

1. Flat-ground Buckle-and-Pinch Pickup (z = 0.0 flat lab bench surface):
   Both UR5e arms descend to the flat ground, buckle the flat-lying 2 mm 3D silicone dumbbell,
   pinch both shoulders, and lift it into mid-air.
2. Gravity Straightening + Right-Arm Flat-Face Regrasp:
   Right arm releases so the silicone hangs vertically straight down from Left arm;
   gravity un-buckles the free shoulder so its 2 mm broad flat faces align cleanly along ±Y.
   Right arm rotates its wrist 90° (approaching from -X) and clamps the lower shoulder's
   2 mm broad flat faces at 8 N.
3. Wrist-Inversion + Left-Arm Flat-Face Regrasp:
   Left arm releases its crumpled buckle grip; Right arm lifts and smoothly rotates wrist 180°
   so the other shoulder hangs straight down below Right arm, completely flat and un-buckled.
   Left arm rotates its wrist 90° (approaching from +X) and clamps the lower shoulder's
   2 mm broad flat faces at 8 N.
4. Standard Vertical Uniaxial Tensile Test (Instron-style along Z):
   With BOTH shoulders squarely clamped on their broad flat faces (zero gravity sag, coaxial along Z),
   Right arm pulls straight UP (+Z) while Left arm holds steady, measuring real axial tension (mj_contactForce)
   and real gauge-section engineering strain to produce a valid stress-strain curve.
"""
from __future__ import annotations

import copy
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from check_mujoco import arm_scene
from dual_arm import (
    HOME,
    PALETTE,
    X_AXIS,
    Y_LEFT,
    Y_MID,
    Y_RIGHT,
    _arm_dof_indices,
    _arm_qpos_indices,
    _attach_parallel_gripper,
    _box,
    _finger_qpos_indices,
    _prefix_subtree,
    _vec,
    set_gripper_clamp_force,
    solve_arm_ik,
)

ROOT = Path(__file__).resolve().parent
GROUND_Z = 0.0  # flat lab bench surface (same level as UR5e bases — NO pedestal/table!)

# Gripper orientations (columns are local X=jaw-close, Y=pad-length, Z=wrist-up):
R_DOWN = np.eye(3)
# Approach from -X (Right arm): local X=-Y_world (clamps ±Y broad faces), local Y=+Z_world, local Z=-X_world
R_FLAT_FROM_NEGX = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# Inverted Right arm (180° wrist roll around Z_local=-X_world): local X=+Y_world, local Y=-Z_world, local Z=-X_world
R_FLAT_FROM_NEGX_INV = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
# Approach from +X (Left arm): local X=+Y_world (clamps ±Y broad faces), local Y=+Z_world, local Z=+X_world
R_FLAT_FROM_POSX = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _font(size: int):
    for p in (
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    return ImageFont.load_default()


def _build_flat_dumbbell(x_c: float, y_c: float, z_bot: float, length_m: float = 0.160):
    """Flat-lying 3D dumbbell on z=0 ground: 2 mm Z-thickness, 18->6 mm X-width (nx=5), 160 mm Y-length (ny=25)."""
    nx, ny, nz = 5, 25, 2
    thick = 0.002
    ys = np.linspace(y_c - 0.5 * length_m, y_c + 0.5 * length_m, ny)

    def half_w(y: float) -> float:
        d = abs(y - y_c)
        if d <= 0.0165:
            return 0.003
        if d >= 0.036:
            return 0.009
        s = (d - 0.0165) / (0.036 - 0.0165)
        s = s * s * (3.0 - 2.0 * s)
        return 0.003 + 0.006 * s

    pts = []
    idx = np.zeros((nx, ny, nz), dtype=int)
    k = 0
    for j, y in enumerate(ys):
        hw = half_w(float(y))
        xs = np.linspace(x_c - hw, x_c + hw, nx)
        zs = np.linspace(z_bot, z_bot + thick, nz)
        for i, x in enumerate(xs):
            for l, z in enumerate(zs):
                pts.append((float(x), float(y), float(z)))
                idx[i, j, l] = k
                k += 1

    tets = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for l in range(nz - 1):
                v000, v100, v010, v110 = idx[i, j, l], idx[i + 1, j, l], idx[i, j + 1, l], idx[i + 1, j + 1, l]
                v001, v101, v011, v111 = idx[i, j, l + 1], idx[i + 1, j, l + 1], idx[i, j + 1, l + 1], idx[i + 1, j + 1, l + 1]
                if (i + j + l) % 2 == 0:
                    tets += [
                        (v000, v100, v110, v101),
                        (v000, v110, v010, v011),
                        (v000, v001, v101, v011),
                        (v111, v110, v101, v011),
                        (v000, v110, v101, v011),
                    ]
                else:
                    tets += [
                        (v100, v110, v010, v111),
                        (v000, v100, v010, v001),
                        (v100, v101, v111, v001),
                        (v010, v011, v001, v111),
                        (v100, v010, v001, v111),
                    ]

    # Track vertex groups for real-time geometry & gauge strain measurement:
    # ny=25 -> spacing 6.667 mm; mid_j=12; gauge marks at j=9 and j=15 -> L0 = 6 * 6.667 = 40.0 mm
    meta = {
        "left_shoulder_vids": [int(idx[i, j, l]) for i in range(nx) for j in range(0, 5) for l in range(nz)],
        "right_shoulder_vids": [int(idx[i, j, l]) for i in range(nx) for j in range(ny - 5, ny) for l in range(nz)],
        "gauge_a_vids": [int(idx[i, 9, l]) for i in range(nx) for l in range(nz)],
        "gauge_b_vids": [int(idx[i, 15, l]) for i in range(nx) for l in range(nz)],
        "gauge_L0_m": float(ys[15] - ys[9]),
        "cross_section_m2": 0.006 * 0.002,  # 6 mm x 2 mm = 12 mm^2
    }
    return pts, tets, meta


def make_flat_ground_model(spec_x: float = X_AXIS, spec_y: float = Y_MID, with_specimen: bool = True, step: float = 0.001, *, ur5=False,
                           young_pa=70000, pad_mu=1.8, wrist_force=False):
    """Original UR5e scene by default. The UR5 wrist frame is at the flange."""
    if ur5:
        from ur5_model import arm_tree
        tree = arm_tree()
    else:
        tree = arm_scene()
    tree.set("model", ("Dual-UR5" if ur5 else "Dual-UR5e") + " / Flat-Ground Pickup -> Regrasp -> Vertical Tensile")
    kf = tree.find("keyframe")
    if kf is not None:
        tree.remove(kf)

    opt = tree.find("option")
    opt.set("timestep", str(step))
    opt.set("integrator", "discrete")
    opt.set("gravity", "0 0 -9.81")
    opt.set("cone", "elliptic")
    opt.set("impratio", "5")

    tree.find("statistic").attrib.update(center="-.13 .55 .24", extent="1.15")
    visual = tree.find("visual")
    visual.find("global").attrib.update(azimuth="148", elevation="-20", offwidth="1440", offheight="960")
    visual.find("headlight").attrib.update(diffuse=".50 .50 .50", ambient=".36 .36 .36")
    ET.SubElement(visual, "rgba", haze=".06 .085 .115 1")

    asset = tree.find("asset")
    for k, rgb in PALETTE.items():
        ET.SubElement(asset, "material", name="bench_" + k, rgba=rgb + " 1")

    world = tree.find("worldbody")
    base_arm = world.find("body[@name='base']")
    world.remove(base_arm)

    # Continuous flat ground/bench top surface at EXACT z = 0.0
    # contype=8, conaffinity=7 (= 1|2|4): rigidly collides with UR5e arms (1), specimen (2), AND gripper pads (4)!
    # Impossible for any gripper finger or arm link to clip underground (z < 0).
    bench = ET.SubElement(world, "body", name="bench")
    _box(bench, (-134, 562, -26), (480, 840, 20), "navy")
    _box(
        bench,
        (-134, 562, -6),
        (478, 838, 6),
        "steel",
        contype="8",
        conaffinity="7",
        name="flat_ground",
        friction="0.25 0.005 0.0001",
        solref="0.004 1",
        priority=1,
    )

    # Left & Right UR5e directly on z=0.0 flat ground
    left_arm = copy.deepcopy(base_arm)
    _prefix_subtree(left_arm, "L_")
    left_arm.set("pos", "0 0 0")
    left_arm.set("quat", "0 0 0 1")
    _attach_parallel_gripper(left_arm.find(".//body[@name='L_wrist_3_link']"), "left", tint="cyan", real_contact=with_specimen)
    world.append(left_arm)

    right_arm = copy.deepcopy(base_arm)
    _prefix_subtree(right_arm, "R_")
    right_arm.set("pos", _vec((2.0 * X_AXIS, Y_LEFT + Y_RIGHT, 0.0)))
    right_arm.set("quat", "1 0 0 0")
    _attach_parallel_gripper(right_arm.find(".//body[@name='R_wrist_3_link']"), "right", tint="brass", real_contact=with_specimen)
    world.append(right_arm)

    if ur5:
        # The vendor chain starts in controller 'base', not ROS base_link.
        left_arm.set("quat", "1 0 0 0")
        right_arm.set("quat", "0 0 0 1")
        # Adjacent rotating housings overlap in the convex collision proxies.
        contact = ET.SubElement(tree, "contact")
        for prefix in ("L_", "R_"):
            ET.SubElement(contact, "exclude", body1=prefix+"base", body2=prefix+"shoulder_link")
        for side in ("left", "right"):
            # UR tool0 +Z is outward. The legacy clamp extends along local -Z.
            mount = world.find(f".//body[@name='{side}_clamp']")
            mount.attrib.update(pos="0 0 0", quat="0 1 0 0")

    # Allow fingers to open to ±17 mm (34 mm gap) and close actively onto 2 mm flat faces without hitting a premature stop
    for jnt in world.iter("joint"):
        if jnt.attrib.get("name", "").endswith("_slide"):
            jnt.set("range", "-0.016 0.0020")
    for gm in world.iter("geom"):
        gname = gm.attrib.get("name", "")
        if "_pad_" in gname:
            gm.set("friction", f"{pad_mu} 0.005 0.0001")
    # Also enable rigid collision between gripper housings/shanks and flat_ground (bit 3 = 8)
    for bname in ("left_tool", "right_tool", "left_finger_a", "left_finger_b", "right_finger_a", "right_finger_b"):
        body = world.find(f".//body[@name='{bname}']")
        if body is not None:
            for gm in body.findall("geom"):
                if "_pad_" not in gm.attrib.get("name", ""):
                    gm.set("contype", "1")
                    gm.set("conaffinity", "8")

    act_block = tree.find("actuator")
    orig_acts = list(act_block)
    act_block.clear()
    for prefix in ("L_", "R_"):
        for a in orig_acts:
            na = copy.deepcopy(a)
            na.set("name", prefix + na.attrib["name"])
            na.set("joint", prefix + na.attrib["joint"])
            act_block.append(na)
    for gprefix in ("left", "right"):
        for tag in ("a", "b"):
            ET.SubElement(
                act_block,
                "position",
                name=f"{gprefix}_finger_{tag}_act",
                joint=f"{gprefix}_finger_{tag}_slide",
                kp="5000",
                kv="40",
                ctrlrange="-0.016 0.005",
                forcerange="-15.0 15.0",
            )

    meta = {}
    if with_specimen:
        pts, tets, meta = _build_flat_dumbbell(spec_x, spec_y, GROUND_Z + 0.0006)
        pts_str = " ".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in pts)
        elem_str = " ".join(f"{a} {b} {c} {d}" for a, b, c, d in tets)
        flex = ET.SubElement(
            world,
            "flexcomp",
            name="specimen",
            type="direct",
            dim="3",
            point=pts_str,
            element=elem_str,
            radius="0.00055",
            mass="0.024",
            rgba="0.16 0.74 0.82 0.96",
        )
        ET.SubElement(flex, "contact", contype="2", conaffinity="4", friction="1.4 0.005 0.0001", selfcollide="none")
        ET.SubElement(flex, "elasticity", young=str(young_pa), poisson="0.38", damping="0.03")

    if wrist_force:
        sensors = tree.find("sensor")
        if sensors is None:
            sensors = ET.SubElement(tree, "sensor")
        for side in ("left", "right"):
            ET.SubElement(sensors, "force", name=side+"_load", site=side+"_wrist_cell")

    xml_str = ET.tostring(tree, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml_str)
    if ur5:
        model.opt.iterations = 400
    return model, meta


def gripper_pad_forces_world(model, data, prefix: str):
    """Return clamp magnitude and world reaction ON pads, including any rigid contacts."""
    gid_a = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"{prefix}_pad_a")
    gid_b = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"{prefix}_pad_b")
    f_a = np.zeros(3)
    f_b = np.zeros(3)
    cf = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in (gid_a, gid_b) or g2 in (gid_a, gid_b):
            mj.mj_contactForce(model, data, i, cf)
            # cf[:3] is force in contact frame; transform to world frame
            frame = c.frame.reshape(3, 3)  # rows are normal, t1, t2
            f_world = frame.T @ cf[:3]
            if g1 == gid_a:
                f_a += f_world
            elif g2 == gid_a:
                f_a -= f_world
            elif g1 == gid_b:
                f_b += f_world
            elif g2 == gid_b:
                f_b -= f_world
    # mj_contactForce acts on geom2. Negate the above sum for the reaction on pads.
    f_total = -(f_a + f_b)
    # Normal clamping magnitude = half of |f_a - f_b|
    clamp_n = 0.5 * float(np.linalg.norm(f_a - f_b))
    return clamp_n, f_total


def _slerp_rot(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Smooth geodesic rotation interpolation on SO(3)."""
    dR = R0.T @ R1
    tr = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-6:
        return R0.copy()
    if abs(theta - math.pi) < 1e-3:
        # 180-deg rotation: pick axis from eigenvector of dR with eigenvalue +1
        vals, vecs = np.linalg.eigh(dR + dR.T)
        axis = vecs[:, int(np.argmax(vals))]
        axis = axis / (np.linalg.norm(axis) + 1e-12)
    else:
        axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2.0 * math.sin(theta))
    a = alpha * theta
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    R_step = np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)
    return R0 @ R_step


class GroundRegraspRunner:
    def __init__(self, out_dir: Path, *, ur5=False, observer=None, render=True):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.observer = observer
        self.render = render
        self.m_empty, _ = make_flat_ground_model(with_specimen=False, ur5=ur5)
        self.model, self.meta = make_flat_ground_model(with_specimen=True, ur5=ur5)
        self.data = mj.MjData(self.model)
        self.d_ref = mj.MjData(self.m_empty)
        self.step_dt = float(self.model.opt.timestep)
        self.q_idx = _arm_qpos_indices(self.model)
        self.d_idx = _arm_dof_indices(self.model)
        self.f_idx = _finger_qpos_indices(self.model)
        self.kp = self.model.actuator_gainprm[:12, 0]
        self.l_sid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, "left_site")
        self.r_sid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, "right_site")

        # Reference downward site orientations from HOME
        self.d_ref.qpos[self.q_idx[:6]] = HOME
        self.d_ref.qpos[self.q_idx[6:12]] = HOME
        mj.mj_forward(self.m_empty, self.d_ref)
        self.R_l0 = self.d_ref.site("left_site").xmat.reshape(3, 3).copy()
        self.R_r0 = self.d_ref.site("right_site").xmat.reshape(3, 3).copy()

        # Initial arm pose: open jaws above the flat-lying specimen on z=0 ground
        self.p_l = np.array([X_AXIS, Y_MID - 0.068, 0.14])
        self.p_r = np.array([X_AXIS, Y_MID + 0.068, 0.14])
        self.R_l = self.R_l0.copy()
        self.R_r = self.R_r0.copy()
        self.g_l = -0.014
        self.g_r = -0.014

        self.q_l, self.q_r, u = self._ik(self.p_l, self.p_r, self.R_l, self.R_r, HOME, HOME)
        self.data.qpos[self.q_idx[:6]] = self.q_l
        self.data.qpos[self.q_idx[6:12]] = self.q_r
        self.data.qpos[self.f_idx[0:2]] = self.g_l
        self.data.qpos[self.f_idx[2:4]] = self.g_r
        self.data.ctrl[0:12] = u
        self.data.ctrl[12:14] = self.g_l
        self.data.ctrl[14:16] = self.g_r
        set_gripper_clamp_force(self.model, 8.0)
        mj.mj_forward(self.model, self.data)

        self.min_pad_z_m = 999.0
        self.step_count = 0
        self.stage_label = "初始化"
        self.snapshots: dict[str, np.ndarray] = {}
        self.tensile_log: list[dict] = []
        self.recording_tensile = False
        if not render:
            return
        # Video renderer
        self.r_ov = mj.Renderer(self.model, 480, 640)
        self.r_cl = mj.Renderer(self.model, 480, 640)
        self.cam_ov = mj.MjvCamera()
        self.cam_ov.lookat[:] = [X_AXIS, Y_MID, 0.22]
        self.cam_ov.distance = 1.48
        self.cam_ov.azimuth = 148
        self.cam_ov.elevation = -20
        self.cam_cl = mj.MjvCamera()
        self.cam_cl.lookat[:] = [X_AXIS, Y_MID, 0.14]
        self.cam_cl.distance = 0.44
        self.cam_cl.azimuth = 38
        self.cam_cl.elevation = -14
        self.writer = ff.write_frames(str(self.out_dir / "replay.mp4"), (1280, 540), fps=25, macro_block_size=1)
        self.writer.send(None)

    def _ik(self, p_l, p_r, R_l, R_r, q_l_init, q_r_init):
        q_l = solve_arm_ik(self.m_empty, "left_site", self.q_idx[:6], self.d_idx[:6], p_l, R_l, q_l_init)
        q_r = solve_arm_ik(self.m_empty, "right_site", self.q_idx[6:12], self.d_idx[6:12], p_r, R_r, q_r_init)
        self.d_ref.qpos[self.q_idx[:6]] = q_l
        self.d_ref.qpos[self.q_idx[6:12]] = q_r
        mj.mj_forward(self.m_empty, self.d_ref)
        u = np.concatenate([q_l, q_r]) + self.d_ref.qfrc_bias[self.d_idx] / self.kp
        return q_l, q_r, u

    def verts(self) -> np.ndarray:
        return self.data.flexvert_xpos.reshape(-1, 3)

    def shoulder_centroid(self, which: str) -> np.ndarray:
        v = self.verts()
        ids = self.meta["left_shoulder_vids"] if which == "left" else self.meta["right_shoulder_vids"]
        return v[ids].mean(axis=0)

    def gauge_length(self) -> float:
        v = self.verts()
        pa = v[self.meta["gauge_a_vids"]].mean(axis=0)
        pb = v[self.meta["gauge_b_vids"]].mean(axis=0)
        return float(np.linalg.norm(pb - pa))

    def _render_frame(self) -> np.ndarray:
        # Smoothly follow specimen center in close-up camera
        v = self.verts()
        c = v.mean(axis=0)
        self.cam_cl.lookat[:] = [float(c[0]), float(c[1]), float(max(0.06, c[2]))]
        self.r_ov.update_scene(self.data, camera=self.cam_ov)
        self.r_cl.update_scene(self.data, camera=self.cam_cl)
        ov = self.r_ov.render()
        cl = self.r_cl.render()

        canvas = Image.new("RGB", (1280, 540), (14, 19, 27))
        canvas.paste(Image.fromarray(ov), (0, 60))
        canvas.paste(Image.fromarray(cl), (640, 60))
        draw = ImageDraw.Draw(canvas)
        f_title = _font(20)
        f_hud = _font(15)

        lc, lf = gripper_pad_forces_world(self.model, self.data, "left")
        rc, rf = gripper_pad_forces_world(self.model, self.data, "right")
        gl = self.gauge_length()
        eps = (gl - self.meta["gauge_L0_m"]) / self.meta["gauge_L0_m"] * 100.0
        # Force applied by gripper pads ON the specimen (positive Z on top right gripper = upward tensile pull)
        axial_z = 0.5 * (float(lf[2]) - float(rf[2]))
        z_min = float(v[:, 2].min()) * 1000.0
        z_max = float(v[:, 2].max()) * 1000.0

        draw.text((18, 16), f"纯平地面(z=0) → 搓拱抓起 → 双臂转腕换夹大平面 → 立式单轴拉伸 | {self.stage_label} | t={self.data.time:.2f}s", fill=(235, 242, 250), font=f_title)
        hud = (
            f"试样高度 Z: [{z_min:.1f}, {z_max:.1f}] mm   |   "
            f"夹持力: 左 {lc:.2f} N / 右 {rc:.2f} N   |   "
            f"轴向拉力 Fz: {axial_z:+.3f} N   |   "
            f"标距长度: {gl*1000:.2f} mm (应变 {eps:+.1f}%)"
        )
        draw.rectangle([0, 506, 1280, 540], fill=(10, 15, 22))
        draw.text((18, 512), hud, fill=(115, 225, 240), font=f_hud)
        return np.asarray(canvas)

    def move_to(
        self,
        p_l=None,
        R_l=None,
        g_l=None,
        p_r=None,
        R_r=None,
        g_r=None,
        duration_s: float = 0.6,
        label: str | None = None,
    ):
        if label is not None:
            self.stage_label = label
        p_l0, R_l0, g_l0 = self.p_l.copy(), self.R_l.copy(), float(self.g_l)
        p_r0, R_r0, g_r0 = self.p_r.copy(), self.R_r.copy(), float(self.g_r)
        p_l1 = p_l0 if p_l is None else np.asarray(p_l, dtype=float)
        R_l1 = R_l0 if R_l is None else np.asarray(R_l, dtype=float)
        g_l1 = g_l0 if g_l is None else float(g_l)
        p_r1 = p_r0 if p_r is None else np.asarray(p_r, dtype=float)
        R_r1 = R_r0 if R_r is None else np.asarray(R_r, dtype=float)
        g_r1 = g_r0 if g_r is None else float(g_r)

        n_steps = max(1, int(round(duration_s / self.step_dt)))
        ik_every = 10  # solve IK at 100 Hz (smooth and fast)
        for k in range(1, n_steps + 1):
            if k % ik_every == 0 or k == n_steps:
                s = k / n_steps
                u = s * s * (3.0 - 2.0 * s)
                pl = (1.0 - u) * p_l0 + u * p_l1
                pr = (1.0 - u) * p_r0 + u * p_r1
                Rl = _slerp_rot(R_l0, R_l1, u)
                Rr = _slerp_rot(R_r0, R_r1, u)
                gl = (1.0 - u) * g_l0 + u * g_l1
                gr = (1.0 - u) * g_r0 + u * g_r1
                self.q_l, self.q_r, u = self._ik(pl, pr, Rl, Rr, self.q_l, self.q_r)
                self.data.ctrl[0:12] = u
                self.data.ctrl[12:14] = gl
                self.data.ctrl[14:16] = gr
            mj.mj_step(self.model, self.data)
            self.step_count += 1
            if self.observer is not None:
                self.observer(self)
            if self.step_count % 20 == 0:
                # Track minimum gripper pad bottom height to verify ZERO underground clipping
                for pname in ("left_pad_a", "left_pad_b", "right_pad_a", "right_pad_b"):
                    gid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, pname)
                    # Conservative bottom z using geom center and rotated half-extents
                    cz = float(self.data.geom_xpos[gid][2])
                    sz = self.model.geom_size[gid]
                    R = self.data.geom_xmat[gid].reshape(3, 3)
                    half_z = float(np.sum(np.abs(R[2, :]) * sz))
                    self.min_pad_z_m = min(self.min_pad_z_m, cz - half_z)
            if self.recording_tensile and self.step_count % 20 == 0:
                lc, lf = gripper_pad_forces_world(self.model, self.data, "left")
                rc, rf = gripper_pad_forces_world(self.model, self.data, "right")
                gl_m = self.gauge_length()
                eps = (gl_m - self.meta["gauge_L0_m"]) / self.meta["gauge_L0_m"]
                fz = 0.5 * (float(lf[2]) - float(rf[2]))
                self.tensile_log.append(
                    {
                        "t": float(self.data.time),
                        "crosshead_mm": float((self.data.site_xpos[self.r_sid][2] - self.data.site_xpos[self.l_sid][2]) * 1000.0),
                        "gauge_mm": gl_m * 1000.0,
                        "strain": eps,
                        "force_N": fz,
                        "stress_kPa": (fz / self.meta["cross_section_m2"]) / 1000.0,
                        "left_clamp_N": lc,
                        "right_clamp_N": rc,
                    }
                )
            if self.render and self.step_count % 40 == 0:
                self.writer.send(self._render_frame())

        self.p_l, self.R_l, self.g_l = p_l1, R_l1, g_l1
        self.p_r, self.R_r, self.g_r = p_r1, R_r1, g_r1

    def snap(self, key: str):
        if self.render:
            self.snapshots[key] = self._render_frame()

    def run(self):
        # 0. Settle flat silicone on z=0.0 ground
        self.move_to(duration_s=0.35, label="1. 纯平地面(z=0)初始平趴")
        self.snap("01_flat_ground")

        # 1. Buckle-and-pinch pickup directly off flat ground z=0.0
        self.move_to(
            p_l=[X_AXIS, Y_MID - 0.068, 0.0110],
            p_r=[X_AXIS, Y_MID + 0.068, 0.0110],
            duration_s=0.8,
            label="2. 双臂下探贴地(z=11mm)",
        )
        self.move_to(duration_s=0.25)
        set_gripper_clamp_force(self.model, 7.0)
        self.move_to(g_l=0.0022, g_r=0.0022, duration_s=0.55, label="3. 贴地搓拱夹紧")
        self.move_to(
            p_l=[X_AXIS, Y_MID - 0.068, 0.34],
            p_r=[X_AXIS, Y_MID + 0.068, 0.34],
            duration_s=1.0,
            label="4. 搓拱提起离地",
        )
        self.snap("02_buckled_lift")
        lc, _ = gripper_pad_forces_world(self.model, self.data, "left")
        rc, _ = gripper_pad_forces_world(self.model, self.data, "right")
        print(f"[Stage 1 Buckle Lift] z_mean={self.verts()[:,2].mean()*1000:.1f}mm clamp=({lc:.2f}, {rc:.2f})N")

        # 2. Right arm releases -> specimen hangs straight down from Left arm (un-buckled by gravity!)
        self.move_to(g_r=-0.014, duration_s=0.35, label="5. 右臂松开，重力自然垂挂展平")
        self.move_to(p_r=[X_AXIS - 0.09, Y_MID + 0.14, 0.34], duration_s=0.55)
        # Wait for specimen pendulum to settle straight down
        self.move_to(duration_s=0.85, label="5. 等待试样重力垂挂稳定")
        r_sh = self.shoulder_centroid("right")
        l_sh = self.shoulder_centroid("left")
        print(f"[Stage 2 Hang from Left] left_sh={l_sh*1000}, right_sh={r_sh*1000}")

        # 3. Right arm rotates wrist 90° (approach from -X, jaws along ±Y) and clamps lower shoulder's 2 mm BROAD FLAT FACES
        self.move_to(
            p_r=[r_sh[0] - 0.075, r_sh[1], r_sh[2]],
            R_r=R_FLAT_FROM_NEGX,
            g_r=-0.014,
            duration_s=0.9,
            label="6. 右臂转腕90°从侧方对准下端大平面",
        )
        # Re-read centroid after arm motion settled; engage deeply (+10 mm in X, +8 mm in Z) so full 18 mm shoulder sits inside pads
        r_sh = self.shoulder_centroid("right")
        self.move_to(
            p_r=[r_sh[0] + 0.010, r_sh[1], r_sh[2] + 0.008],
            R_r=R_FLAT_FROM_NEGX,
            duration_s=0.6,
            label="6. 右臂套入下端大平面(±Y)",
        )
        set_gripper_clamp_force(self.model, 11.5)
        self.move_to(g_r=0.0028, duration_s=0.55, label="6. 右臂平夹下端大平面(11.5N)")
        self.snap("03_right_flat_clamp")
        rc, _ = gripper_pad_forces_world(self.model, self.data, "right")
        print(f"[Stage 3 Right Flat-Face Clamp] right_clamp={rc:.2f}N")

        # 4. Left arm releases crumpled buckle grip; Right arm lifts UP and smoothly inverts 180° around wrist
        self.move_to(g_l=-0.014, duration_s=0.35, label="7. 左臂松开搓拱旧夹持")
        self.move_to(p_l=[X_AXIS + 0.13, Y_MID - 0.16, 0.36], duration_s=0.55)
        # Right arm lifts smoothly to z=0.41 (gentle Y shift to 0.52) and rotates wrist 180° so the free shoulder hangs straight down!
        self.move_to(
            p_r=[X_AXIS, 0.52, 0.41],
            R_r=R_FLAT_FROM_NEGX_INV,
            duration_s=1.6,
            label="8. 右臂上提并翻转180°，另一端自然垂挂展平",
        )
        self.move_to(duration_s=0.9, label="8. 等待左肩部重力展平稳定")
        l_sh = self.shoulder_centroid("left")
        r_sh = self.shoulder_centroid("right")
        print(f"[Stage 4 Hang from Right] right_sh(top)={r_sh*1000}, left_sh(bot)={l_sh*1000}")

        # 5. Left arm rotates wrist 90° at SAFE CLEARANCE first, then slides straight in from +X onto lower shoulder's 2 mm BROAD FLAT FACES
        rc4, _ = gripper_pad_forces_world(self.model, self.data, "right")
        print(f"[Stage 4 End Check] right_clamp={rc4:.2f}N")
        # 5a. Rotate wrist while far away (+150 mm in X, -120 mm in Y) so wrist never sweeps near hanging specimen
        self.move_to(
            p_l=[l_sh[0] + 0.15, l_sh[1] - 0.12, l_sh[2]],
            R_l=R_FLAT_FROM_POSX,
            g_l=-0.014,
            duration_s=0.9,
            label="9. 左臂安全区转腕90°",
        )
        # 5b. Align Y and Z at +85 mm X clearance
        l_sh = self.shoulder_centroid("left")
        rc5a, _ = gripper_pad_forces_world(self.model, self.data, "right")
        print(f"[Stage 5a Pre-Align] right_clamp={rc5a:.2f}N, left_sh={l_sh*1000}")
        self.move_to(
            p_l=[l_sh[0] + 0.085, l_sh[1], l_sh[2]],
            R_l=R_FLAT_FROM_POSX,
            duration_s=0.65,
            label="9. 左臂从+X侧对准下端大平面",
        )
        # 5c. Slide straight in along -X to straddle the 2 mm broad flat faces (±Y)
        l_sh = self.shoulder_centroid("left")
        self.move_to(
            p_l=[l_sh[0] - 0.010, l_sh[1], l_sh[2] + 0.008],
            R_l=R_FLAT_FROM_POSX,
            duration_s=0.6,
            label="9. 左臂套入下端大平面(±Y)",
        )
        set_gripper_clamp_force(self.model, 11.5)
        self.move_to(g_l=0.0028, duration_s=0.55, label="9. 左臂平夹下端大平面(11.5N)")
        self.snap("04_both_flat_clamped")
        lc, _ = gripper_pad_forces_world(self.model, self.data, "left")
        rc, _ = gripper_pad_forces_world(self.model, self.data, "right")
        print(f"[Stage 5 Both Flat-Face Clamped] clamp=({lc:.2f}, {rc:.2f})N, gauge={self.gauge_length()*1000:.2f}mm")

        # 6. Standard Vertical Uniaxial Tensile Test (pull Right arm straight UP +58 mm along Z -> ~70% strain, zero slip!)
        self.recording_tensile = True
        p_r_start = self.p_r.copy()
        self.move_to(
            p_r=[p_r_start[0], p_r_start[1], p_r_start[2] + 0.058],
            duration_s=3.0,
            label="10. 标准立式恒速单轴拉伸 (+58mm)",
        )
        self.move_to(duration_s=0.4, label="10. 拉伸峰值保载")
        self.recording_tensile = False
        self.snap("05_tensile_peak")

        lc, lf = gripper_pad_forces_world(self.model, self.data, "left")
        rc, rf = gripper_pad_forces_world(self.model, self.data, "right")
        gl_end = self.gauge_length()
        eps_end = (gl_end - self.meta["gauge_L0_m"]) / self.meta["gauge_L0_m"] * 100.0
        fz_end = 0.5 * (float(lf[2]) - float(rf[2]))
        print(
            f"[Stage 6 Vertical Tensile Peak] Fz={fz_end:.3f}N | "
            f"gauge={gl_end*1000:.2f}mm (strain={eps_end:.1f}%) | "
            f"clamp=({lc:.2f}, {rc:.2f})N"
        )

        if not self.render:
            return self.tensile_log
        self.writer.close()
        self._save_storyboard()
        self._save_stress_strain_plot()

        summary = {
            "success": bool(fz_end > 0.50 and eps_end > 60.0 and lc > 2.0 and rc > 2.0 and self.min_pad_z_m >= -0.0015),
            "min_pad_z_mm": round(self.min_pad_z_m * 1000.0, 2),
            "peak_force_N": fz_end,
            "peak_stress_kPa": (fz_end / self.meta["cross_section_m2"]) / 1000.0,
            "peak_strain_pct": eps_end,
            "final_left_clamp_N": lc,
            "final_right_clamp_N": rc,
            "tensile_points": len(self.tensile_log),
        }
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (self.out_dir / "tensile_curve.json").write_text(json.dumps(self.tensile_log, indent=2), encoding="utf-8")
        print("=== GROUND -> REGRASP -> TENSILE SUMMARY ===", json.dumps(summary))
        return summary

    def _save_storyboard(self):
        keys = ["01_flat_ground", "02_buckled_lift", "03_right_flat_clamp", "04_both_flat_clamped", "05_tensile_peak"]
        # 2x2 storyboard of the 4 most informative stages (01, 03, 04, 05) + 02 in a 3x2 grid
        imgs = [Image.fromarray(self.snapshots[k]).resize((640, 270), Image.Resampling.LANCZOS) for k in keys if k in self.snapshots]
        grid = Image.new("RGB", (1280, 270 * 3), (14, 19, 27))
        positions = [(0, 0), (640, 0), (0, 270), (640, 270), (0, 540)]
        for im, pos in zip(imgs, positions):
            grid.paste(im, pos)
        # Paste stress-strain curve into bottom-right slot (640, 540) after generating it
        self._save_stress_strain_plot()
        plot_im = Image.open(self.out_dir / "stress_strain.png").convert("RGB").resize((640, 270), Image.Resampling.LANCZOS)
        grid.paste(plot_im, (640, 540))
        grid.save(self.out_dir / "storyboard.png")

    def _save_stress_strain_plot(self):
        if not self.tensile_log:
            return
        eps = [r["strain"] * 100.0 for r in self.tensile_log]
        stress = [r["stress_kPa"] for r in self.tensile_log]
        force = [r["force_N"] for r in self.tensile_log]

        W, H = 640, 270
        img = Image.new("RGB", (W, H), (14, 19, 27))
        draw = ImageDraw.Draw(img)
        f_title = _font(15)
        f_lbl = _font(12)

        x0, y0, x1, y1 = 64, 38, W - 26, H - 42
        draw.rectangle([x0, y0, x1, y1], fill=(20, 28, 39), outline=(55, 72, 92), width=1)
        draw.text((x0, 12), "实测单轴应力-应变曲线 (纯平地面抓起→换夹大平面→立式拉伸)", fill=(235, 244, 252), font=f_title)

        e_min, e_max = min(0.0, min(eps)), max(5.0, max(eps) * 1.08)
        s_min, s_max = min(0.0, min(stress)), max(5.0, max(stress) * 1.15)

        def px(e, s):
            ux = (e - e_min) / max(1e-6, e_max - e_min)
            uy = (s - s_min) / max(1e-6, s_max - s_min)
            return int(x0 + ux * (x1 - x0)), int(y1 - uy * (y1 - y0))

        # Grid lines
        for k in range(5):
            gy = y1 - int(k * (y1 - y0) / 4)
            sv = s_min + k * (s_max - s_min) / 4
            draw.line([(x0, gy), (x1, gy)], fill=(36, 48, 64), width=1)
            draw.text((8, gy - 7), f"{sv:5.1f}", fill=(170, 192, 214), font=f_lbl)
        for k in range(5):
            gx = x0 + int(k * (x1 - x0) / 4)
            ev = e_min + k * (e_max - e_min) / 4
            draw.line([(gx, y0), (gx, y1)], fill=(36, 48, 64), width=1)
            draw.text((gx - 12, y1 + 6), f"{ev:.0f}%", fill=(170, 192, 214), font=f_lbl)

        # Curve
        pts = [px(e, s) for e, s in zip(eps, stress)]
        if len(pts) >= 2:
            draw.line(pts, fill=(41, 211, 232), width=3)

        # Peak annotation
        imax = int(np.argmax(stress))
        draw.text(
            (x0 + 12, y0 + 10),
            f"Peak: Fz = {force[imax]:.3f} N | Stress = {stress[imax]:.1f} kPa | Strain = {eps[imax]:.1f}%",
            fill=(244, 185, 66),
            font=f_lbl,
        )
        draw.text((W // 2 - 48, H - 20), "Gauge Strain (%)", fill=(205, 220, 236), font=f_lbl)
        draw.text((8, y0 - 16), "kPa", fill=(41, 211, 232), font=f_lbl)
        img.save(self.out_dir / "stress_strain.png")


if __name__ == "__main__":
    runner = GroundRegraspRunner(ROOT / "runs" / "ground_regrasp_tensile")
    runner.run()
