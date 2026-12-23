"""Zero-Hint Autonomous Experiment with local Qwen4-35B-A3B on the flat-ground (z=0) dual-UR5e tensile bench.

NO strategy hints are given in the prompt (no mention of buckling, gravity hanging, wrist-inversion,
or vertical pulling). Qwen4-35B-A3B only receives:
  - Factual workspace & specimen geometry (flat ground z=0, 2 mm silicone dumbbell)
  - Factual goal (pick up specimen from flat ground and stretch gauge section >= 15% strain with >= 0.25 N tension)
  - General 3D arm/gripper primitives (approach_dir, jaw_close_axis, open/close with force)
  - Live dual-camera images + real contact force & gauge-strain telemetry after every action.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from dual_arm import HOME, X_AXIS, Y_MID, _arm_dof_indices, _arm_qpos_indices, _finger_qpos_indices, set_gripper_clamp_force, solve_arm_ik
from ground_regrasp_tensile import (
    _font,
    _slerp_rot,
    gripper_pad_forces_world,
    make_flat_ground_model,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "qwen4_zero_hint_tensile_v2"

AXIS_MAP = {
    "+x": np.array([1.0, 0.0, 0.0]),
    "-x": np.array([-1.0, 0.0, 0.0]),
    "+y": np.array([0.0, 1.0, 0.0]),
    "-y": np.array([0.0, -1.0, 0.0]),
    "+z": np.array([0.0, 0.0, 1.0]),
    "-z": np.array([0.0, 0.0, -1.0]),
}


def build_rot(approach_dir: str, jaw_close_axis: str) -> np.ndarray:
    """Build valid SO(3) rotation matrix for gripper site from (approach_dir, jaw_close_axis).

    In gripper local frame:
      - local -Z is the direction the fingertips point (= approach_dir)
      - local +X is the parallel jaw closing axis (= jaw_close_axis)
      - local +Y = local Z x local X (pad length axis, 27 mm)
    """
    a = AXIS_MAP.get(approach_dir.lower().strip())
    j = AXIS_MAP.get(jaw_close_axis.lower().strip())
    if a is None or j is None:
        raise ValueError(f"Invalid axes: approach_dir={approach_dir}, jaw_close_axis={jaw_close_axis}")
    z_local = -a
    x_local = j
    if abs(float(np.dot(z_local, x_local))) > 0.1:
        raise ValueError(f"jaw_close_axis ({jaw_close_axis}) must be perpendicular to approach_dir ({approach_dir})")
    y_local = np.cross(z_local, x_local)
    y_local /= np.linalg.norm(y_local)
    return np.column_stack([x_local, y_local, z_local])


class ZeroHintTensileEnv:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.m_empty, _ = make_flat_ground_model(with_specimen=False)
        self.model, self.meta = make_flat_ground_model(with_specimen=True)
        self.data = mj.MjData(self.model)
        self.d_ref = mj.MjData(self.m_empty)
        self.step_dt = float(self.model.opt.timestep)
        self.q_idx = _arm_qpos_indices(self.model)
        self.d_idx = _arm_dof_indices(self.model)
        self.f_idx = _finger_qpos_indices(self.model)
        self.kp = self.model.actuator_gainprm[:12, 0]
        self.l_sid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, "left_site")
        self.r_sid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, "right_site")

        # Initial open pose above specimen
        self.p_l = np.array([X_AXIS, Y_MID - 0.068, 0.16])
        self.p_r = np.array([X_AXIS, Y_MID + 0.068, 0.16])
        self.R_l = build_rot("-z", "+x")
        self.R_r = build_rot("-z", "+x")
        self.g_l = -0.014
        self.g_r = -0.014
        self.clamp_force = 8.0

        self.q_l, self.q_r, u = self._ik(self.p_l, self.p_r, self.R_l, self.R_r, HOME, HOME)
        self.data.qpos[self.q_idx[:6]] = self.q_l
        self.data.qpos[self.q_idx[6:12]] = self.q_r
        self.data.qpos[self.f_idx[0:2]] = self.g_l
        self.data.qpos[self.f_idx[2:4]] = self.g_r
        self.data.ctrl[0:12] = u
        self.data.ctrl[12:14] = self.g_l
        self.data.ctrl[14:16] = self.g_r
        set_gripper_clamp_force(self.model, self.clamp_force)
        mj.mj_forward(self.model, self.data)

        self.r_ov = mj.Renderer(self.model, 480, 640)
        self.r_cl = mj.Renderer(self.model, 480, 640)
        self.cam_ov = mj.MjvCamera()
        self.cam_ov.lookat[:] = [X_AXIS, Y_MID, 0.22]
        self.cam_ov.distance = 1.48
        self.cam_ov.azimuth = 148
        self.cam_ov.elevation = -20
        self.cam_cl = mj.MjvCamera()
        self.cam_cl.lookat[:] = [X_AXIS, Y_MID, 0.10]
        self.cam_cl.distance = 0.44
        self.cam_cl.azimuth = 165
        self.cam_cl.elevation = -18

        self.writer = ff.write_frames(str(self.out_dir / "replay.mp4"), (1280, 540), fps=25, macro_block_size=1)
        self.writer.send(None)
        self.step_count = 0
        self.label = "初始：2 mm 硅胶平趴纯平地面 (z=0)"
        self.turn_frames: list[tuple[str, np.ndarray]] = []
        self.peak_tension_N = 0.0
        self.peak_strain_pct = 0.0

        # Let specimen settle on z=0 ground
        self.step_hold(0.30)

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

    def telemetry(self) -> dict:
        v = self.verts()
        l_sh = v[self.meta["left_shoulder_vids"]].mean(axis=0)
        r_sh = v[self.meta["right_shoulder_vids"]].mean(axis=0)
        pa = v[self.meta["gauge_a_vids"]].mean(axis=0)
        pb = v[self.meta["gauge_b_vids"]].mean(axis=0)
        gl = float(np.linalg.norm(pb - pa))
        strain_pct = (gl - self.meta["gauge_L0_m"]) / self.meta["gauge_L0_m"] * 100.0

        lc, lf = gripper_pad_forces_world(self.model, self.data, "left")
        rc, rf = gripper_pad_forces_world(self.model, self.data, "right")
        # Real tension along specimen axis (unit vector from left_sh to right_sh)
        axis = r_sh - l_sh
        an = float(np.linalg.norm(axis))
        if an > 1e-4:
            u = axis / an
            # lf/rf are forces on gripper from specimen? Remember in ground_regrasp_tensile:
            # lf[2] was positive when specimen pulled UP on bottom left gripper, rf[2] negative when pulling DOWN on top right gripper
            # So tension along u (from L to R) = 0.5 * (dot(lf, u) - dot(rf, u))
            axial_tension = 0.5 * (float(np.dot(lf, u)) - float(np.dot(rf, u)))
        else:
            axial_tension = 0.0

        if axial_tension > self.peak_tension_N and lc > 0.3 and rc > 0.3:
            self.peak_tension_N = axial_tension
        if strain_pct > self.peak_strain_pct and lc > 0.3 and rc > 0.3 and axial_tension > 0.15:
            self.peak_strain_pct = strain_pct

        return {
            "time_s": round(float(self.data.time), 2),
            "ground_z_m": 0.0,
            "left_gripper_pos_m": [round(float(x), 4) for x in self.data.site_xpos[self.l_sid]],
            "right_gripper_pos_m": [round(float(x), 4) for x in self.data.site_xpos[self.r_sid]],
            "left_clamp_force_N": round(lc, 3),
            "right_clamp_force_N": round(rc, 3),
            "left_contact_force_xyz_N": [round(float(x), 3) for x in lf],
            "right_contact_force_xyz_N": [round(float(x), 3) for x in rf],
            "specimen_z_range_m": [round(float(v[:, 2].min()), 4), round(float(v[:, 2].max()), 4)],
            "specimen_left_shoulder_xyz_m": [round(float(x), 4) for x in l_sh],
            "specimen_right_shoulder_xyz_m": [round(float(x), 4) for x in r_sh],
            "gauge_length_mm": round(gl * 1000.0, 2),
            "gauge_L0_mm": round(self.meta["gauge_L0_m"] * 1000.0, 2),
            "gauge_strain_pct": round(strain_pct, 2),
            "axial_tension_N": round(axial_tension, 3),
            "peak_valid_tension_N": round(self.peak_tension_N, 3),
            "peak_valid_strain_pct": round(self.peak_strain_pct, 2),
        }

    def render_frame(self) -> np.ndarray:
        v = self.verts()
        c = v.mean(axis=0)
        self.cam_cl.lookat[:] = [float(c[0]), float(c[1]), float(max(0.05, c[2]))]
        self.r_ov.update_scene(self.data, camera=self.cam_ov)
        self.r_cl.update_scene(self.data, camera=self.cam_cl)
        ov = self.r_ov.render()
        cl = self.r_cl.render()

        canvas = Image.new("RGB", (1280, 540), (14, 19, 27))
        canvas.paste(Image.fromarray(ov), (0, 60))
        canvas.paste(Image.fromarray(cl), (640, 60))
        draw = ImageDraw.Draw(canvas)
        f_title = _font(18)
        f_hud = _font(14)

        t = self.telemetry()
        draw.text((16, 18), f"Qwen4-35B-A3B Zero-Hint 自主探索 (纯平地面 z=0) | {self.label} | t={t['time_s']:.2f}s", fill=(235, 242, 250), font=f_title)
        hud = (
            f"试样 Z: [{t['specimen_z_range_m'][0]*1000:.1f}, {t['specimen_z_range_m'][1]*1000:.1f}] mm  |  "
            f"夹持力: 左 {t['left_clamp_force_N']:.2f}N / 右 {t['right_clamp_force_N']:.2f}N  |  "
            f"轴向拉力: {t['axial_tension_N']:+.3f}N  |  "
            f"标距: {t['gauge_length_mm']:.1f}mm (应变 {t['gauge_strain_pct']:+.1f}%)"
        )
        draw.rectangle([0, 508, 1280, 540], fill=(10, 15, 22))
        draw.text((16, 514), hud, fill=(115, 225, 240), font=f_hud)
        return np.asarray(canvas)

    def frame_b64(self) -> str:
        arr = self.render_frame()
        im = Image.fromarray(arr).resize((960, 405), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def step_hold(self, duration_s: float):
        self.move(duration_s=duration_s)

    def move(self, p_l=None, R_l=None, g_l=None, p_r=None, R_r=None, g_r=None, duration_s: float = 0.6, label: str | None = None):
        if label:
            self.label = label
        p_l0, R_l0, g_l0 = self.p_l.copy(), self.R_l.copy(), float(self.g_l)
        p_r0, R_r0, g_r0 = self.p_r.copy(), self.R_r.copy(), float(self.g_r)
        p_l1 = p_l0 if p_l is None else np.clip(np.asarray(p_l, dtype=float), [-0.45, 0.25, 0.009], [0.20, 0.85, 0.55])
        R_l1 = R_l0 if R_l is None else np.asarray(R_l, dtype=float)
        g_l1 = g_l0 if g_l is None else float(g_l)
        p_r1 = p_r0 if p_r is None else np.clip(np.asarray(p_r, dtype=float), [-0.45, 0.25, 0.009], [0.20, 0.85, 0.55])
        R_r1 = R_r0 if R_r is None else np.asarray(R_r, dtype=float)
        g_r1 = g_r0 if g_r is None else float(g_r)

        duration_s = float(np.clip(duration_s, 0.2, 2.5))
        n_steps = max(1, int(round(duration_s / self.step_dt)))
        for k in range(1, n_steps + 1):
            if k % 10 == 0 or k == n_steps:
                s = k / n_steps
                u = s * s * (3.0 - 2.0 * s)
                pl = (1.0 - u) * p_l0 + u * p_l1
                pr = (1.0 - u) * p_r0 + u * p_r1
                Rl = _slerp_rot(R_l0, R_l1, u)
                Rr = _slerp_rot(R_r0, R_r1, u)
                gl = (1.0 - u) * g_l0 + u * g_l1
                gr = (1.0 - u) * g_r0 + u * g_r1
                self.q_l, self.q_r, ctrl_u = self._ik(pl, pr, Rl, Rr, self.q_l, self.q_r)
                self.data.ctrl[0:12] = ctrl_u
                self.data.ctrl[12:14] = gl
                self.data.ctrl[14:16] = gr
            mj.mj_step(self.model, self.data)
            self.step_count += 1
            if self.step_count % 20 == 0:
                _ = self.telemetry()  # update peaks
            if self.step_count % 40 == 0:
                self.writer.send(self.render_frame())

        # Wait until both arms settle to target (like real robot moveL(wait=True), max 0.35 s)
        settle_steps = int(round(0.35 / self.step_dt))
        for ks in range(1, settle_steps + 1):
            mj.mj_step(self.model, self.data)
            self.step_count += 1
            if self.step_count % 20 == 0:
                _ = self.telemetry()
            if self.step_count % 40 == 0:
                self.writer.send(self.render_frame())
            if ks >= 80 and ks % 20 == 0:
                err_l = float(np.linalg.norm(self.data.site_xpos[self.l_sid] - p_l1))
                err_r = float(np.linalg.norm(self.data.site_xpos[self.r_sid] - p_r1))
                if err_l < 0.0015 and err_r < 0.0015:
                    break

        self.p_l, self.R_l, self.g_l = p_l1, R_l1, g_l1
        self.p_r, self.R_r, self.g_r = p_r1, R_r1, g_r1

    def close(self):
        self.writer.close()
        if self.turn_frames:
            # Pick 4 evenly spaced keyframes for 2x2 storyboard
            idxs = np.linspace(0, len(self.turn_frames) - 1, min(4, len(self.turn_frames)), dtype=int)
            grid = Image.new("RGB", (1280, 540), (14, 19, 27))
            slots = [(0, 0), (640, 0), (0, 270), (640, 270)]
            for idx, pos in zip(idxs, slots):
                im = Image.fromarray(self.turn_frames[int(idx)][1]).resize((640, 270), Image.Resampling.LANCZOS)
                grid.paste(im, pos)
            grid.save(self.out_dir / "storyboard.png")


SYSTEM_PROMPT = """You are an autonomous robotics agent controlling two 6-DOF UR5e robot arms with parallel rubber-pad grippers in a real-physics MuJoCo simulation.

Physical setup (factual geometry only):
- Both UR5e arms sit on a continuous flat lab bench at z = 0.000 m (no raised pedestal, no stand, no table edge).
- A soft 3D silicone dumbbell specimen (length 160 mm along Y, shoulder width 18 mm along X, gauge width 6 mm, thickness 2 mm along Z, gauge length L0 = 40.0 mm) lies completely flat on the z = 0.000 m ground.
- Each parallel gripper has two rubber pads (27 mm x 22 mm, high friction mu=1.8). When pointing straight down (approach_dir='-z'), the fingertip center site at z = 0.011 m places the bottom of the pads ~1 mm above the z = 0.000 m ground.
- You can orient either gripper freely using `approach_dir` (the world direction the fingertips point: '-z', '+x', '-x', '+y', '-y') and `jaw_close_axis` (the perpendicular world axis along which the two parallel pads squeeze together: '+x', '-x', '+y', '-y', '+z', '-z').
- All contacts are real Coulomb friction — there are NO artificial welds or glue.

Your goal:
1. Pick up the flat 2 mm silicone dumbbell from the z = 0.000 m ground.
2. Clamp it properly with both grippers and perform a valid uniaxial tensile test, achieving at least +15% gauge strain (`gauge_strain_pct >= 15.0`) AND real positive axial tension (`axial_tension_N >= 0.25`) while both grippers hold steadily without slipping.
3. Observe visual images and force/strain telemetry after each action. If an attempt fails or slips, diagnose why from the physics and adapt your strategy!
4. When done (or if you determine the task cannot be completed), call `done` with your verdict and honest engineering summary.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "observe",
            "description": "Capture current dual-camera view and full force/pose/strain telemetry without moving.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_arms",
            "description": "Smoothly move left and/or right gripper center sites to target [x, y, z] (meters) with optional orientation (approach_dir, jaw_close_axis). Omit an arm to keep it stationary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "left": {
                        "type": "object",
                        "properties": {
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                            "z": {"type": "number"},
                            "approach_dir": {"type": "string", "enum": ["-z", "+x", "-x", "+y", "-y"]},
                            "jaw_close_axis": {"type": "string", "enum": ["+x", "-x", "+y", "-y", "+z", "-z"]},
                        },
                        "required": ["x", "y", "z"],
                    },
                    "right": {
                        "type": "object",
                        "properties": {
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                            "z": {"type": "number"},
                            "approach_dir": {"type": "string", "enum": ["-z", "+x", "-x", "+y", "-y"]},
                            "jaw_close_axis": {"type": "string", "enum": ["+x", "-x", "+y", "-y", "+z", "-z"]},
                        },
                        "required": ["x", "y", "z"],
                    },
                    "duration_s": {"type": "number", "default": 0.8},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_gripper",
            "description": "Open or close one or both parallel grippers with specified clamping force (1.0 to 12.0 N).",
            "parameters": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right", "both"]},
                    "action": {"type": "string", "enum": ["open", "close"]},
                    "clamp_force_N": {"type": "number", "default": 10.0},
                    "duration_s": {"type": "number", "default": 0.55},
                },
                "required": ["arm", "action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait",
            "description": "Hold current arm poses for duration_s seconds (e.g. let soft specimen settle under gravity).",
            "parameters": {
                "type": "object",
                "properties": {"duration_s": {"type": "number", "default": 0.6}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Finish the experiment and report outcome.",
            "parameters": {
                "type": "object",
                "properties": {
                    "success": {"type": "boolean"},
                    "summary": {"type": "string"},
                },
                "required": ["success", "summary"],
            },
        },
    },
]


def call_qwen(messages: list[dict], api_key: str) -> dict:
    base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "qwen4-35b-a3b")
    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0.2,
        "max_tokens": 1200,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY (or LLM_API_KEY) before running.")
    env = ZeroHintTensileEnv(OUT_DIR)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Begin. First inspect the scene with `observe`, then plan and execute the flat-ground pickup and uniaxial tensile test."},
    ]
    trace = []
    t0 = time.time()
    max_turns = 20
    final_done = None

    for turn in range(1, max_turns + 1):
        resp = call_qwen(messages, api_key)
        msg = resp["choices"][0]["message"]
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []
        messages.append(msg)

        print(f"\n--- Turn {turn} ({time.time() - t0:.1f}s) ---")
        if reasoning:
            print(f"[Reasoning] {reasoning[:320].replace(chr(10), ' ')}...")
        if content:
            print(f"[Content] {content[:240]}")

        turn_entry = {"turn": turn, "reasoning": reasoning, "content": content, "calls": []}
        if not tool_calls:
            messages.append({"role": "user", "content": "Please call a tool to continue or call `done`."})
            trace.append(turn_entry)
            continue

        for tc in tool_calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except Exception as e:
                args = {}
            print(f"[Tool] {name}({json.dumps(args, ensure_ascii=False)})")
            result_info = {}
            try:
                if name == "observe":
                    env.label = f"Turn {turn}: observe()"
                elif name == "move_arms":
                    p_l = R_l = p_r = R_r = None
                    if "left" in args and args["left"]:
                        ld = args["left"]
                        p_l = [ld["x"], ld["y"], ld["z"]]
                        if "approach_dir" in ld and "jaw_close_axis" in ld:
                            R_l = build_rot(ld["approach_dir"], ld["jaw_close_axis"])
                    if "right" in args and args["right"]:
                        rd = args["right"]
                        p_r = [rd["x"], rd["y"], rd["z"]]
                        if "approach_dir" in rd and "jaw_close_axis" in rd:
                            R_r = build_rot(rd["approach_dir"], rd["jaw_close_axis"])
                    env.move(p_l=p_l, R_l=R_l, p_r=p_r, R_r=R_r, duration_s=float(args.get("duration_s", 0.8)), label=f"Turn {turn}: move_arms")
                elif name == "set_gripper":
                    arm = args["arm"]
                    act = args["action"]
                    cf = float(np.clip(args.get("clamp_force_N", 10.0), 1.0, 12.0))
                    set_gripper_clamp_force(env.model, cf)
                    g_val = 0.0028 if act == "close" else -0.014
                    g_l = g_val if arm in ("left", "both") else None
                    g_r = g_val if arm in ("right", "both") else None
                    env.move(g_l=g_l, g_r=g_r, duration_s=float(args.get("duration_s", 0.55)), label=f"Turn {turn}: {arm} {act} ({cf:.1f}N)")
                elif name == "wait":
                    env.move(duration_s=float(args.get("duration_s", 0.6)), label=f"Turn {turn}: wait")
                elif name == "done":
                    final_done = args
                else:
                    result_info["error"] = f"Unknown tool {name}"
            except Exception as exc:
                result_info["error"] = str(exc)

            telem = env.telemetry()
            result_info["telemetry"] = telem
            turn_entry["calls"].append({"name": name, "args": args, "result": result_info})
            env.turn_frames.append((f"T{turn}:{name}", env.render_frame()))

            # Tool result text + image observation
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result_info, ensure_ascii=False)})
            if name != "done":
                b64 = env.frame_b64()
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Updated camera view after Turn {turn} `{name}`."},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }
                )
        trace.append(turn_entry)
        if final_done is not None:
            break

    final_telem = env.telemetry()
    env.close()
    verified_success = bool(final_telem["peak_valid_strain_pct"] >= 15.0 and final_telem["peak_valid_tension_N"] >= 0.25)
    summary = {
        "verified_success": verified_success,
        "model_claimed_success": None if final_done is None else bool(final_done.get("success")),
        "model_summary": None if final_done is None else final_done.get("summary"),
        "turns": len(trace),
        "elapsed_s": round(time.time() - t0, 1),
        "final_telemetry": final_telem,
    }
    (OUT_DIR / "trace.json").write_text(json.dumps({"summary": summary, "trace": trace}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== QWEN4 ZERO-HINT VERDICT ===", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
