"""Dual-UR5e + downward parallel grippers + 90-deg upright 3D silicone dumbbell with REAL frictional contact (MuJoCo 4.0.1)."""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from check_mujoco import arm_scene

HOME = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 0.0]) * np.pi / 2

# Geometry in meters (world frame):
# Left UR5e base at (0, 0, 0), quat="0 0 0 1" -> downward parallel gripper center at (-0.134, 0.492, 0.360)
# Right UR5e base at (-0.268, 1.124, 0), quat="1 0 0 0" -> downward parallel gripper center at (-0.134, 0.632, 0.360)
# Specimen is 90-deg upright: 2 mm thickness along X, 18 mm -> 6 mm width along Z, 160 mm total length along Y
# (clamped inside 20 mm-long rubber pads centered at Y_LEFT and Y_RIGHT -> 140 mm center-to-center, 120 mm clear span).
X_AXIS = -0.134
Y_LEFT = 0.492
Y_RIGHT = 0.632
Z_AXIS = 0.360
Y_MID = 0.5 * (Y_LEFT + Y_RIGHT)
INITIAL_GAP_M = Y_RIGHT - Y_LEFT  # 0.140 m = 140 mm center-to-center

PALETTE = {
    "ink": "0.075 0.108 0.145",
    "navy": "0.125 0.192 0.245",
    "steel": "0.55 0.645 0.71",
    "light": "0.8 0.866 0.9",
    "cyan": "0.045 0.8 0.8",
    "brass": "1 0.64 0.15",
    "orange": "0.96 0.32 0.095",
    "rubber": "0.04 0.052 0.064",
}


@dataclass
class SpecimenConfig:
    young_pa: float = 70_000.0        # Ecoflex 00-30 ballpark (~70 kPa)
    poisson: float = 0.38
    damping: float = 0.03
    mass_kg: float = 0.024
    length_m: float = 0.160           # total length (10 mm overhang past each gripper center = 20 mm clamped per end)
    gauge_width_m: float = 0.006      # 6 mm narrow section (along Z, upright)
    shoulder_width_m: float = 0.018   # 18 mm clamped shoulders (along Z, upright)
    thickness_m: float = 0.002        # 2 mm thickness (along X, pinched perpendicularly by parallel jaws)
    ny: int = 33                      # 5 mm axial spacing (32 * 5 mm = 160 mm) -> exact 25 mm gauge
    nx: int = 2
    nz: int = 3
    friction: str = "1.2 0.005 0.0001"
    rgba: str = "0.16 0.74 0.82 0.96"


def _vec(v) -> str:
    return " ".join(f"{float(a):.10g}" for a in v)


def _geo(parent, kind, xyz_mm, half_mm, mat, quat=None, contype="0", conaffinity="0", name=None, friction=None, solref=None, priority=None):
    attrs = dict(
        type=kind,
        pos=_vec(np.array(xyz_mm) * 0.001),
        size=_vec(np.array(half_mm) * 0.001),
        material="bench_" + mat,
        contype=contype,
        conaffinity=conaffinity,
        mass="0",
    )
    if quat:
        attrs["quat"] = quat
    if name:
        attrs["name"] = name
    if friction:
        attrs["friction"] = friction
    if solref:
        attrs["solref"] = solref
    if priority is not None:
        attrs["priority"] = str(priority)
    return ET.SubElement(parent, "geom", **attrs)


def _box(p, xyz_mm, half_mm, color, **kw):
    return _geo(p, "box", xyz_mm, half_mm, color, **kw)


def _cyl(p, xyz_mm, half_mm, color, along_x=False, **kw):
    return _geo(p, "cylinder", xyz_mm, half_mm, color, "1 0 1 0" if along_x else None, **kw)


def _attach_parallel_gripper(wrist, prefix: str, tint: str, real_contact: bool = True):
    """Mount a downward-pointing (-Z) force-controlled 2-finger parallel gripper pinching along X."""
    tool = ET.SubElement(wrist, "body", name=f"{prefix}_clamp", pos="0 .1 0", quat="1 1 0 0")
    ET.SubElement(tool, "inertial", pos="0 0 -.068", mass=".58", diaginertia=".00118 .00122 .00038")
    ET.SubElement(tool, "site", name=f"{prefix}_wrist_cell", size=".0001", rgba="0 0 0 0")

    # Wrist flange & F/T sensor collar (vertical along -Z)
    for z, r, h, c in [
        (-5, 31, 5, "navy"),
        (-13, 27, 3, "steel"),
        (-24, 30, 8, "ink"),
        (-24, 30.4, 2, tint),
        (-36, 25, 4, "light"),
    ]:
        _cyl(tool, (0, 0, z), (r, h), c)

    # Parallel gripper actuator housing & linear guide rail
    _box(tool, (0, 0, -56), (34, 17, 16), "navy")
    _box(tool, (0, 0, -68), (32, 13, 4.5), "steel")
    _box(tool, (0, 17.3, -56), (30, 0.5, 2.2), tint)
    _box(tool, (0, -17.3, -56), (30, 0.5, 2.2), tint)

    # Grip center site right between the two downward fingertips (world Z_AXIS = 0.360)
    carrier = ET.SubElement(tool, "body", name=f"{prefix}_face", pos="0 0 -.128")
    ET.SubElement(carrier, "inertial", pos="0 0 0", mass=".02", diaginertia=".00001 .00001 .00001")
    ET.SubElement(carrier, "site", name=f"{prefix}_site", size=".0001", rgba="0 0 0 0")

    # Two force-controlled parallel fingers pointing straight down (-Z), pinching across specimen 2 mm thickness (X axis).
    # Positive slide q moves each finger INWARD toward x=0 to clamp the 2 mm upright specimen face!
    # Contact bitmask: pads = contype 4 / conaffinity 2, specimen = contype 2 / conaffinity 4 (pads never collide with each other).
    ct = "4" if real_contact else "0"
    ca = "2" if real_contact else "0"
    for tag, sx in (("a", -1), ("b", 1)):
        fb = ET.SubElement(tool, "body", name=f"{prefix}_finger_{tag}", pos="0 0 -.072")
        ET.SubElement(fb, "inertial", pos=f"{sx * 0.008:.4f} 0 -.032", mass=".06", diaginertia=".00004 .00004 .00002")
        # Axis points INWARD (-sx, 0, 0) so positive q closes the parallel jaws onto the 2 mm specimen.
        ET.SubElement(
            fb,
            "joint",
            name=f"{prefix}_finger_{tag}_slide",
            type="slide",
            axis=f"{-sx} 0 0",
            range="-0.015 0.0020",
            limited="true",
            damping="4.0",
        )
        # Upper carriage block on linear rail (visual)
        _box(fb, (sx * 10.5, 0, -6), (6.5, 11, 7), "light")
        # Vertical downward finger shank (visual)
        _box(fb, (sx * 9.5, 0, -32), (3.8, 10.5, 22), "steel")
        _box(fb, (sx * 13.5, 0, -32), (0.35, 3.0, 14), tint)
        # Rigid backing plate behind rubber pad (visual)
        _box(fb, (sx * 6.2, 0, -56), (2.2, 13.5, 11.5), "light")
        # REAL CONTACT rubber friction pad (priority=1 so stiff rubber solref dominates soft flex default)
        _box(
            fb,
            (sx * 2.95, 0, -56),
            (1.5, 13.5, 11.0),
            "rubber",
            contype=ct,
            conaffinity=ca,
            name=f"{prefix}_pad_{tag}",
            friction="1.5 0.005 0.0001",
            solref="0.004 1",
            priority=1,
        )

    return carrier


def _prefix_subtree(elem: ET.Element, prefix: str):
    for node in elem.iter():
        if node.tag in ("body", "joint", "site", "geom") and "name" in node.attrib:
            node.set("name", prefix + node.attrib["name"])


def _build_upright_dumbbell_mesh(cfg: SpecimenConfig):
    """Generate 90-deg upright 3D tetrahedral dumbbell mesh (2 mm X-thickness, 18->6 mm Z-width, 160 mm Y-length)."""
    y0 = Y_MID - 0.5 * cfg.length_m
    y1 = Y_MID + 0.5 * cfg.length_m
    ys = np.linspace(y0, y1, cfg.ny)

    def half_width(y: float) -> float:
        d = abs(y - Y_MID)
        if d <= 0.0165:
            return cfg.gauge_width_m * 0.5
        if d >= 0.036:
            return cfg.shoulder_width_m * 0.5
        s = (d - 0.0165) / (0.036 - 0.0165)
        s = s * s * (3.0 - 2.0 * s)
        return cfg.gauge_width_m * 0.5 + (cfg.shoulder_width_m - cfg.gauge_width_m) * 0.5 * s

    pts = []
    idx = np.zeros((cfg.nx, cfg.ny, cfg.nz), dtype=int)
    k = 0
    for j, y in enumerate(ys):
        hw = half_width(float(y))
        xs = np.linspace(X_AXIS - cfg.thickness_m * 0.5, X_AXIS + cfg.thickness_m * 0.5, cfg.nx)
        zs = np.linspace(Z_AXIS - hw, Z_AXIS + hw, cfg.nz)
        for i, x in enumerate(xs):
            for l, z in enumerate(zs):
                pts.append((float(x), float(y), float(z)))
                idx[i, j, l] = k
                k += 1

    tets = []
    for i in range(cfg.nx - 1):
        for j in range(cfg.ny - 1):
            for l in range(cfg.nz - 1):
                v000 = idx[i, j, l]
                v100 = idx[i + 1, j, l]
                v010 = idx[i, j + 1, l]
                v110 = idx[i + 1, j + 1, l]
                v001 = idx[i, j, l + 1]
                v101 = idx[i + 1, j, l + 1]
                v011 = idx[i, j + 1, l + 1]
                v111 = idx[i + 1, j + 1, l + 1]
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

    # Gauge marks on the visible front (+X) face along mid-height (Z_AXIS), exact 25.0 mm apart (5 * 5 mm)
    front_x = cfg.nx - 1
    mid_z = cfg.nz // 2
    mid_y = cfg.ny // 2
    g1 = int(idx[front_x, mid_y - 2, mid_z])
    g2 = int(idx[front_x, mid_y + 3, mid_z])
    # End vertices inside left & right gripper pads for slip measurement
    end_left = int(idx[front_x, 2, mid_z])
    end_right = int(idx[front_x, cfg.ny - 3, mid_z])
    return {
        "pts": pts,
        "tets": tets,
        "gauge_ids": (g1, g2),
        "end_ids": (end_left, end_right),
    }


def make_dual_arm_model(
    cfg: SpecimenConfig | None = None,
    with_specimen: bool = True,
    step: float = 0.001,
):
    """Build Dual-UR5e + downward force-controlled parallel grippers + upright 3D dumbbell (real contact)."""
    cfg = cfg or SpecimenConfig()
    tree = arm_scene()
    tree.set("model", "Dual-UR5e / Real-Contact Parallel Gripper + 3D Silicone Dumbbell")
    kf = tree.find("keyframe")
    if kf is not None:
        tree.remove(kf)

    opt = tree.find("option")
    opt.set("timestep", str(step))
    opt.set("integrator", "discrete")
    opt.set("gravity", "0 0 -9.81")
    opt.set("cone", "elliptic")
    opt.set("impratio", "5")

    tree.find("statistic").attrib.update(center="-.13 .56 .36", extent="1.15")
    visual = tree.find("visual")
    visual.find("global").attrib.update(azimuth="148", elevation="-22", offwidth="1440", offheight="960")
    visual.find("headlight").attrib.update(diffuse=".45 .45 .45", ambient=".32 .32 .32")
    ET.SubElement(visual, "rgba", haze=".06 .085 .115 1")

    asset = tree.find("asset")
    for k, rgb in PALETTE.items():
        ET.SubElement(asset, "material", name="bench_" + k, rgba=rgb + " 1")

    world = tree.find("worldbody")
    base_arm = world.find("body[@name='base']")
    world.remove(base_arm)

    # Optical bench
    bench = ET.SubElement(world, "body", name="bench")
    _box(bench, (-134, 562, -22), (460, 820, 21.5), "navy")
    _box(bench, (-134, 562, -4), (458, 818, 3.5), "steel")
    for y in range(-200, 1350, 100):
        _box(bench, (-134, y, -0.45), (458, 3, 0.15), "ink")
    scale = ET.SubElement(bench, "body", name="scale", pos=_vec((X_AXIS + 0.024, Y_LEFT, Z_AXIS - 0.036)))
    _box(scale, (0, 70, 0), (2, 125, 7), "ink")
    _box(scale, (2.1, 70, 0), (0.2, 125, 6), "steel")
    for i in range(-45, 186, 5):
        length = 5.5 if i % 10 == 0 else 3.2
        _box(scale, (2.35, i, 5.5 - length / 2), (0.09, 0.16 if i % 10 == 0 else 0.08, length / 2), "ink")

    # Left UR5e -> downward parallel gripper at (-0.134, 0.492, 0.360)
    left_arm = copy.deepcopy(base_arm)
    _prefix_subtree(left_arm, "L_")
    left_arm.set("pos", "0 0 0")
    left_arm.set("quat", "0 0 0 1")
    left_wrist = left_arm.find(".//body[@name='L_wrist_3_link']")
    _attach_parallel_gripper(left_wrist, "left", tint="cyan", real_contact=with_specimen)
    world.append(left_arm)

    # Right UR5e -> downward parallel gripper at (-0.134, 0.632, 0.360)
    right_arm = copy.deepcopy(base_arm)
    _prefix_subtree(right_arm, "R_")
    right_arm.set("pos", _vec((2.0 * X_AXIS, Y_LEFT + Y_RIGHT, 0.0)))
    right_arm.set("quat", "1 0 0 0")
    right_wrist = right_arm.find(".//body[@name='R_wrist_3_link']")
    _attach_parallel_gripper(right_wrist, "right", tint="brass", real_contact=with_specimen)
    world.append(right_arm)

    # Actuators: 12 UR5e position servos + 4 force-controlled parallel finger motors (N)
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
                ctrlrange="-0.015 0.005",
                forcerange="-12.0 12.0",
            )

    meta = {"gauge_ids": None, "end_ids": None, "with_specimen": with_specimen, "cfg": cfg}

    if with_specimen:
        mesh = _build_upright_dumbbell_mesh(cfg)
        meta["gauge_ids"] = mesh["gauge_ids"]
        meta["end_ids"] = mesh["end_ids"]
        pts_str = " ".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh["pts"])
        elem_str = " ".join(f"{a} {b} {c} {d}" for a, b, c, d in mesh["tets"])

        flex = ET.SubElement(
            world,
            "flexcomp",
            name="specimen",
            type="direct",
            dim="3",
            point=pts_str,
            element=elem_str,
            radius="0.00055",
            mass=str(cfg.mass_kg),
            rgba=cfg.rgba,
        )
        # Contact group: specimen (contype=2, conaffinity=4) collides ONLY with rubber pads (contype=4, conaffinity=2)
        ET.SubElement(
            flex,
            "contact",
            contype="2",
            conaffinity="4",
            friction=cfg.friction,
            selfcollide="none",
        )
        ET.SubElement(
            flex,
            "elasticity",
            young=str(cfg.young_pa),
            poisson=str(cfg.poisson),
            damping=str(cfg.damping),
        )

        # Visual gauge mark beads on the front (+X) upright face of the specimen
        for mname in ("gauge_mark_1", "gauge_mark_2"):
            mb = ET.SubElement(world, "body", name=mname, mocap="true", pos=_vec((X_AXIS, Y_MID, Z_AXIS)))
            ET.SubElement(
                mb,
                "geom",
                type="sphere",
                size="0.0014",
                material="bench_orange",
                contype="0",
                conaffinity="0",
            )

    sensor = ET.SubElement(tree, "sensor")
    ET.SubElement(sensor, "force", name="left_wrist_cell", site="left_wrist_cell")
    ET.SubElement(sensor, "force", name="right_wrist_cell", site="right_wrist_cell")

    xml_str = ET.tostring(tree, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml_str)
    return model, meta


def _arm_qpos_indices(model: mj.MjModel) -> list[int]:
    names = [
        "L_shoulder_pan_joint", "L_shoulder_lift_joint", "L_elbow_joint",
        "L_wrist_1_joint", "L_wrist_2_joint", "L_wrist_3_joint",
        "R_shoulder_pan_joint", "R_shoulder_lift_joint", "R_elbow_joint",
        "R_wrist_1_joint", "R_wrist_2_joint", "R_wrist_3_joint",
    ]
    return [int(model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n)]) for n in names]


def _arm_dof_indices(model: mj.MjModel) -> list[int]:
    names = [
        "L_shoulder_pan_joint", "L_shoulder_lift_joint", "L_elbow_joint",
        "L_wrist_1_joint", "L_wrist_2_joint", "L_wrist_3_joint",
        "R_shoulder_pan_joint", "R_shoulder_lift_joint", "R_elbow_joint",
        "R_wrist_1_joint", "R_wrist_2_joint", "R_wrist_3_joint",
    ]
    return [int(model.jnt_dofadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n)]) for n in names]


def _finger_qpos_indices(model: mj.MjModel) -> list[int]:
    out = []
    for g in ("left", "right"):
        for t in ("a", "b"):
            jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, f"{g}_finger_{t}_slide")
            if jid >= 0:
                out.append(int(model.jnt_qposadr[jid]))
    return out


def set_gripper_clamp_force(model: mj.MjModel, clamp_force_N: float):
    """Set programmable clamping force limit (N) on the 4 parallel gripper finger actuators."""
    if model.nu >= 16:
        f = max(0.05, float(clamp_force_N))
        model.actuator_forcerange[12:16, 0] = -f
        model.actuator_forcerange[12:16, 1] = f


def reset_home(model: mj.MjModel, ctrl_home: np.ndarray | None = None, clamp_force_N: float = 8.0) -> mj.MjData:
    """Create MjData at symmetric HOME with parallel fingers clamping at `clamp_force_N`."""
    set_gripper_clamp_force(model, clamp_force_N)
    data = mj.MjData(model)
    arm_q_idx = _arm_qpos_indices(model)
    data.qpos[arm_q_idx[:6]] = HOME
    data.qpos[arm_q_idx[6:12]] = HOME
    for jid in _finger_qpos_indices(model):
        data.qpos[jid] = 0.00055
    if ctrl_home is not None:
        data.ctrl[:12] = ctrl_home
    else:
        data.ctrl[:6] = HOME
        data.ctrl[6:12] = HOME
    if model.nu >= 16:
        data.ctrl[12:16] = 0.005
    mj.mj_forward(model, data)
    return data


def update_gauge_markers(model: mj.MjModel, data: mj.MjData, meta: dict):
    """Sync visual orange gauge beads to the actual material vertices on the +X face of upright specimen."""
    if not meta.get("with_specimen") or meta.get("gauge_ids") is None:
        return
    g1, g2 = meta["gauge_ids"]
    for idx_m, vid in enumerate((g1, g2)):
        p = data.flexvert_xpos[vid].copy()
        p[0] += 0.0008  # sit cleanly on front (+X) upright face
        data.mocap_pos[idx_m] = p


def gripper_contact_forces(model: mj.MjModel, data: mj.MjData) -> dict[str, float]:
    """Sum real MuJoCo contact forces on left & right parallel gripper pads.

    Note: MuJoCo 4.0.1's `sensor/force` skips flex contact forces; `mj_contactForce` returns
    the exact physical normal clamping force and axial friction tension transmitted to each gripper.
    """
    fL = np.zeros(3)
    fR = np.zeros(3)
    normL = 0.0
    normR = 0.0
    f6 = np.zeros(6)
    for ci in range(data.ncon):
        c = data.contact[ci]
        g1 = model.geom(c.geom1).name if c.geom1 >= 0 else ""
        g2 = model.geom(c.geom2).name if c.geom2 >= 0 else ""
        is_L = g1.startswith("left_pad_") or g2.startswith("left_pad_")
        is_R = g1.startswith("right_pad_") or g2.startswith("right_pad_")
        if not (is_L or is_R):
            continue
        mj.mj_contactForce(model, data, ci, f6)
        fw = c.frame.reshape(3, 3).T @ f6[:3]
        # Force applied BY specimen ON gripper pad
        if g1.startswith("left_pad_"):
            fL -= fw
            normL += abs(f6[0])
        elif g2.startswith("left_pad_"):
            fL += fw
            normL += abs(f6[0])
        if g1.startswith("right_pad_"):
            fR -= fw
            normR += abs(f6[0])
        elif g2.startswith("right_pad_"):
            fR += fw
            normR += abs(f6[0])
    # Divide normal sum by 2 (two opposing pads pinching the same specimen face)
    return {
        "left_axial_N": float(fL[1]),
        "right_axial_N": float(fR[1]),
        "left_clamp_N": float(0.5 * normL),
        "right_clamp_N": float(0.5 * normR),
    }


def wrist_force_world(model: mj.MjModel, data: mj.MjData, sensor_name: str) -> np.ndarray:
    """Return world-frame force vector on the named wrist (combining real flex contact force)."""
    cf = gripper_contact_forces(model, data)
    if sensor_name == "left_wrist_cell":
        return np.array([0.0, cf["left_axial_N"], 0.0])
    if sensor_name == "right_wrist_cell":
        return np.array([0.0, cf["right_axial_N"], 0.0])
    sid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, sensor_name)
    R = data.site_xmat[sid].reshape(3, 3)
    return R @ data.sensor(sensor_name).data


def solve_arm_ik(
    model: mj.MjModel,
    site_name: str,
    qpos_idx: list[int],
    dof_idx: list[int],
    target_pos: np.ndarray,
    target_mat: np.ndarray,
    q_init: np.ndarray,
    iters: int = 35,
) -> np.ndarray:
    d = reset_home(model, clamp_force_N=0.0)
    d.qpos[qpos_idx] = q_init
    sid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, site_name)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    for _ in range(iters):
        mj.mj_forward(model, d)
        ep = target_pos - d.site_xpos[sid]
        R_cur = d.site_xmat[sid].reshape(3, 3)
        R_err = target_mat @ R_cur.T
        er = 0.5 * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ])
        err = np.concatenate([ep, er])
        if np.linalg.norm(ep) < 1e-7 and np.linalg.norm(er) < 1e-6:
            break
        mj.mj_jacSite(model, d, jacp, jacr, sid)
        J = np.vstack([jacp[:, dof_idx], jacr[:, dof_idx]])
        dq = np.linalg.solve(J.T @ J + 1e-6 * np.eye(6), J.T @ err)
        d.qpos[qpos_idx] += dq
    return d.qpos[qpos_idx].copy()


def build_symmetric_pull_table(model_empty: mj.MjModel, max_pull_m: float = 0.120, n_pts: int = 241):
    """Precompute smooth IK + unloaded gravity-feedforward table: total_pull_m -> u[12]."""
    d0 = reset_home(model_empty, clamp_force_N=0.0)
    pL0 = d0.site("left_site").xpos.copy()
    pR0 = d0.site("right_site").xpos.copy()
    RL0 = d0.site("left_site").xmat.reshape(3, 3).copy()
    RR0 = d0.site("right_site").xmat.reshape(3, 3).copy()
    q_idx = _arm_qpos_indices(model_empty)
    d_idx = _arm_dof_indices(model_empty)
    kp = model_empty.actuator_gainprm[:12, 0]

    pulls = np.linspace(0.0, max_pull_m, n_pts)
    u_tab = np.zeros((n_pts, 12))
    qL = HOME.copy()
    qR = HOME.copy()
    d_ref = reset_home(model_empty, clamp_force_N=0.0)
    for i, dp in enumerate(pulls):
        qL = solve_arm_ik(model_empty, "left_site", q_idx[:6], d_idx[:6], pL0 + np.array([0.0, -0.5 * dp, 0.0]), RL0, qL)
        qR = solve_arm_ik(model_empty, "right_site", q_idx[6:12], d_idx[6:12], pR0 + np.array([0.0, +0.5 * dp, 0.0]), RR0, qR)
        d_ref.qpos[q_idx[:6]] = qL
        d_ref.qpos[q_idx[6:12]] = qR
        d_ref.qvel[:] = 0.0
        mj.mj_forward(model_empty, d_ref)
        q_full = np.concatenate([qL, qR])
        u_tab[i] = q_full + d_ref.qfrc_bias[d_idx] / kp
    return pulls, u_tab


def interp_pull_cmd(pulls: np.ndarray, u_tab: np.ndarray, pull_m: float) -> np.ndarray:
    pull_m = float(np.clip(pull_m, pulls[0], pulls[-1]))
    return np.array([np.interp(pull_m, pulls, u_tab[:, j]) for j in range(12)])


if __name__ == "__main__":
    m_empty, _ = make_dual_arm_model(with_specimen=False)
    pulls, u_tab = build_symmetric_pull_table(m_empty, max_pull_m=0.120)
    m, meta = make_dual_arm_model(with_specimen=True)

    for clamp_F in (5.0, 0.50):
        d = reset_home(m, ctrl_home=u_tab[0], clamp_force_N=clamp_F)
        # 0.15s settle grip, then 2.35s pull by 90 mm
        for k in range(2600):
            t = k * 0.001
            s = np.clip((t - 0.15) / 2.35, 0.0, 1.0)
            s_sm = s * s * (3.0 - 2.0 * s)
            d.ctrl[:12] = interp_pull_cmd(pulls, u_tab, 0.090 * s_sm)
            d.ctrl[12:16] = 0.005
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        gap_mm = (d.site("right_site").xpos[1] - d.site("left_site").xpos[1]) * 1000
        g1, g2 = meta["gauge_ids"]
        eL, eR = meta["end_ids"]
        gauge_mm = float(np.linalg.norm(d.flexvert_xpos[g2] - d.flexvert_xpos[g1]) * 1000)
        end_span_mm = float((d.flexvert_xpos[eR, 1] - d.flexvert_xpos[eL, 1]) * 1000)
        slip_mm = (gap_mm - 140.0) - (end_span_mm - 140.0)
        cf = gripper_contact_forces(m, d)
        print(f"=== Clamp Force Command = {clamp_F:.2f} N ===")
        print(f"  gap: {gap_mm:.2f} mm, specimen end span: {end_span_mm:.2f} mm, total slip: {slip_mm:.2f} mm")
        print(f"  gauge: {gauge_mm:.2f} mm ({(gauge_mm-25)/25*100:.1f}% strain)")
        print(f"  contact forces: { {k: round(v, 3) for k, v in cf.items()} }")
