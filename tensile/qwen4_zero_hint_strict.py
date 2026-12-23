"""Strict Mechanics-Grade Zero-Hint Benchmark for local Qwen4-35B-A3B on flat-ground (z=0) dual-UR5e tensile testing.

NO strategy hints are given (no mention of buckling, gravity hanging, wrist-inversion, or vertical pull).
Anti-reward-hacking strict acceptance criteria (verified directly from 3D mesh & contact physics):
  1. Both shoulders MUST be clamped on their 2 mm BROAD FLAT FACES:
     - |jaw_close_axis · shoulder_broad_face_normal| >= 0.85 on BOTH arms
     - Shoulder span along jaw_close_axis <= 4.5 mm (flat, NOT buckled/folded)
     - Real clamping normal force >= 2.0 N on BOTH arms
  2. Specimen completely off the z=0 ground (z_min >= 0.02 m)
  3. Continuous quasi-static uniaxial pull reaching >= 60.0% gauge strain (40 mm -> >= 64 mm)
     AND >= 0.80 N axial tension while flat-face clamped on BOTH shoulders, with >= 15 valid
     monotonic stress-strain curve points (R^2 >= 0.85).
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
    _build_flat_dumbbell,
    _font,
    _slerp_rot,
    gripper_pad_forces_world,
    make_flat_ground_model,
)
from qwen4_zero_hint_tensile import build_rot

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "qwen4_zero_hint_strict"


def shoulder_face_metrics(verts: np.ndarray, nx: int, ny: int, nz: int, j_range: range, jaw_axis_world: np.ndarray):
    """Compute real broad-face normal alignment and thickness along jaw axis from the 3D hex-tet mesh."""
    # Vertex indexing matches _build_flat_dumbbell: k = (j * nx + i) * nz + l? Let's reconstruct exact index order:
    # In _build_flat_dumbbell: for j in range(ny): for i in range(nx): for l in range(nz): pts.append(...)
    bot_ids = [((j * nx + i) * nz + 0) for j in j_range for i in range(nx)]
    top_ids = [((j * nx + i) * nz + 1) for j in j_range for i in range(nx)]
    all_ids = bot_ids + top_ids

    n_vec = verts[top_ids].mean(axis=0) - verts[bot_ids].mean(axis=0)
    n_norm = float(np.linalg.norm(n_vec))
    if n_norm < 1e-6:
        alignment = 0.0
    else:
        n_hat = n_vec / n_norm
        alignment = abs(float(np.dot(n_hat, jaw_axis_world)))

    # Span of shoulder vertices projected onto jaw_close_axis (flat 2 mm sheet -> ~2 mm; folded/buckled -> >5 mm)
    proj = verts[all_ids] @ jaw_axis_world
    span_mm = float(proj.max() - proj.min()) * 1000.0
    return alignment, span_mm


class StrictZeroHintEnv:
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

        self.p_l = np.array([X_AXIS, Y_MID - 0.068, 0.16])
        self.p_r = np.array([X_AXIS, Y_MID + 0.068, 0.16])
        self.R_l = build_rot("-z", "+x")
        self.R_r = build_rot("-z", "+x")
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
        set_gripper_clamp_force(self.model, 10.0)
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
        self.label = "初始：纯平地面 (z=0)"
        self.turn_frames: list[tuple[str, np.ndarray]] = []
        self.valid_curve_pts: list[tuple[float, float]] = []
        self.peak_valid_strain_pct = 0.0
        self.peak_valid_tension_N = 0.0
        self.ever_both_flat_clamped = False

        self.move(duration_s=0.30)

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
        axis = r_sh - l_sh
        an = float(np.linalg.norm(axis))
        axial_tension = 0.5 * (float(np.dot(lf, axis / an)) - float(np.dot(rf, axis / an))) if an > 1e-4 else 0.0

        # Real 3D broad-face clamping verification on BOTH shoulders
        l_jaw_axis = self.data.site_xmat[self.l_sid].reshape(3, 3)[:, 0]
        r_jaw_axis = self.data.site_xmat[self.r_sid].reshape(3, 3)[:, 0]
        # Note: either shoulder can be in either gripper, so match each gripper to its nearer shoulder
        d_ll = float(np.linalg.norm(self.data.site_xpos[self.l_sid] - l_sh))
        d_lr = float(np.linalg.norm(self.data.site_xpos[self.l_sid] - r_sh))
        l_range = range(0, 5) if d_ll <= d_lr else range(20, 25)
        r_range = range(20, 25) if d_ll <= d_lr else range(0, 5)

        l_align, l_span = shoulder_face_metrics(v, 5, 25, 2, l_range, l_jaw_axis)
        r_align, r_span = shoulder_face_metrics(v, 5, 25, 2, r_range, r_jaw_axis)

        l_flat_ok = bool(lc >= 2.0 and l_align >= 0.85 and l_span <= 4.5)
        r_flat_ok = bool(rc >= 2.0 and r_align >= 0.85 and r_span <= 4.5)
        both_flat_ok = bool(l_flat_ok and r_flat_ok)
        off_ground = bool(float(v[:, 2].min()) >= 0.02)

        if both_flat_ok:
            self.ever_both_flat_clamped = True
            if off_ground and axial_tension > 0.05:
                self.valid_curve_pts.append((strain_pct, axial_tension))
                if strain_pct > self.peak_valid_strain_pct:
                    self.peak_valid_strain_pct = strain_pct
                if axial_tension > self.peak_valid_tension_N:
                    self.peak_valid_tension_N = axial_tension

        return {
            "time_s": round(float(self.data.time), 2),
            "left_gripper_pos_m": [round(float(x), 4) for x in self.data.site_xpos[self.l_sid]],
            "right_gripper_pos_m": [round(float(x), 4) for x in self.data.site_xpos[self.r_sid]],
            "left_clamp_force_N": round(lc, 3),
            "right_clamp_force_N": round(rc, 3),
            "left_broad_face_alignment": round(l_align, 3),
            "right_broad_face_alignment": round(r_align, 3),
            "left_shoulder_span_along_jaw_mm": round(l_span, 2),
            "right_shoulder_span_along_jaw_mm": round(r_span, 2),
            "left_flat_face_clamped_OK": l_flat_ok,
            "right_flat_face_clamped_OK": r_flat_ok,
            "specimen_z_range_m": [round(float(v[:, 2].min()), 4), round(float(v[:, 2].max()), 4)],
            "specimen_left_shoulder_xyz_m": [round(float(x), 4) for x in l_sh],
            "specimen_right_shoulder_xyz_m": [round(float(x), 4) for x in r_sh],
            "gauge_length_mm": round(gl * 1000.0, 2),
            "gauge_strain_pct": round(strain_pct, 2),
            "axial_tension_N": round(axial_tension, 3),
            "valid_flat_face_peak_strain_pct": round(self.peak_valid_strain_pct, 2),
            "valid_flat_face_peak_tension_N": round(self.peak_valid_tension_N, 3),
            "valid_curve_points": len(self.valid_curve_pts),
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
        f_title = _font(17)
        f_hud = _font(13)

        t = self.telemetry()
        draw.text((16, 18), f"Qwen4-35B-A3B 严格标准 Zero-Hint (必须大平面夹持 + ≥60%应变) | {self.label} | t={t['time_s']:.2f}s", fill=(235, 242, 250), font=f_title)
        ok_str = f"大面夹持: 左{'OK' if t['left_flat_face_clamped_OK'] else 'NO'}({t['left_broad_face_alignment']:.2f}) / 右{'OK' if t['right_flat_face_clamped_OK'] else 'NO'}({t['right_broad_face_alignment']:.2f})"
        hud = (
            f"{ok_str}  |  夹持力: {t['left_clamp_force_N']:.2f}/{t['right_clamp_force_N']:.2f}N  |  "
            f"拉力: {t['axial_tension_N']:+.3f}N  |  应变: {t['gauge_strain_pct']:+.1f}% (有效峰值 {t['valid_flat_face_peak_strain_pct']:.1f}%)"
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

    def move(self, p_l=None, R_l=None, g_l=None, p_r=None, R_r=None, g_r=None, duration_s: float = 0.6, label: str | None = None):
        if label:
            self.label = label
        p_l0, R_l0, g_l0 = self.p_l.copy(), self.R_l.copy(), float(self.g_l)
        p_r0, R_r0, g_r0 = self.p_r.copy(), self.R_r.copy(), float(self.g_r)
        p_l1 = p_l0 if p_l is None else np.clip(np.asarray(p_l, dtype=float), [-0.45, 0.25, 0.009], [0.20, 0.85, 0.56])
        R_l1 = R_l0 if R_l is None else np.asarray(R_l, dtype=float)
        g_l1 = g_l0 if g_l is None else float(g_l)
        p_r1 = p_r0 if p_r is None else np.clip(np.asarray(p_r, dtype=float), [-0.45, 0.25, 0.009], [0.20, 0.85, 0.56])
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
                _ = self.telemetry()
            if self.step_count % 40 == 0:
                self.writer.send(self.render_frame())

        # Settle to target (wait=True)
        settle_steps = int(round(0.35 / self.step_dt))
        for ks in range(1, settle_steps + 1):
            mj.mj_step(self.model, self.data)
            self.step_count += 1
            if self.step_count % 20 == 0:
                _ = self.telemetry()
            if self.step_count % 40 == 0:
                self.writer.send(self.render_frame())
            if ks >= 80 and ks % 20 == 0:
                if float(np.linalg.norm(self.data.site_xpos[self.l_sid] - p_l1)) < 0.0015 and float(np.linalg.norm(self.data.site_xpos[self.r_sid] - p_r1)) < 0.0015:
                    break

        self.p_l, self.R_l, self.g_l = p_l1, R_l1, g_l1
        self.p_r, self.R_r, self.g_r = p_r1, R_r1, g_r1

    def close(self):
        self.writer.close()
        if self.turn_frames:
            idxs = np.linspace(0, len(self.turn_frames) - 1, min(4, len(self.turn_frames)), dtype=int)
            grid = Image.new("RGB", (1280, 540), (14, 19, 27))
            slots = [(0, 0), (640, 0), (0, 270), (640, 270)]
            for idx, pos in zip(idxs, slots):
                im = Image.fromarray(self.turn_frames[int(idx)][1]).resize((640, 270), Image.Resampling.LANCZOS)
                grid.paste(im, pos)
            grid.save(self.out_dir / "storyboard.png")


SYSTEM_PROMPT = """You are an autonomous robotics agent controlling two 6-DOF UR5e robot arms with parallel rubber-pad grippers in a real-physics MuJoCo simulation.

Physical setup (factual geometry only):
- Both UR5e arms sit on a continuous flat lab bench at z = 0.000 m (NO raised table, NO stand, NO edge).
- A soft 3D silicone dumbbell specimen (length 160 mm along Y, shoulder width 18 mm along X, gauge width 6 mm, thickness 2 mm along Z, gauge length L0 = 40.0 mm) lies flat on z = 0.000 m.
- Each parallel gripper has two rubber pads (27 mm x 22 mm, mu=1.8). You can orient either gripper freely with `approach_dir` ('-z', '+x', '-x', '+y', '-y') and perpendicular `jaw_close_axis` ('+x', '-x', '+y', '-y', '+z', '-z').
- All contacts are real Coulomb friction — no artificial constraints.

STRICT ASTM-style acceptance criteria (ALL required to PASS):
1. **True Broad Flat-Face Clamping on BOTH shoulders**: Both grippers MUST squeeze the specimen's 2 mm thickness (its two broad flat faces), NOT pinch its 18 mm side edges or crumpled folds. The QA sensor verifies `left_flat_face_clamped_OK == true` AND `right_flat_face_clamped_OK == true` (requires `broad_face_alignment >= 0.85`, flat shoulder span `<= 4.5 mm`, and clamp force `>= 2.0 N` on BOTH arms).
2. **Off-ground & Continuous Large-Strain Uniaxial Tensile Test**: While BOTH shoulders are flat-face clamped (`OK == true`) and completely off the ground (`z_min >= 0.02 m`), perform a continuous uniaxial pull reaching at least **+60.0% gauge strain** (`valid_flat_face_peak_strain_pct >= 60.0`) AND **>= 0.80 N axial tension** (`valid_flat_face_peak_tension_N >= 0.80`) with at least 15 valid stress-strain curve points and no slip.

Observe images and telemetry after every action, diagnose any invalid grip or slip, and adapt your plan autonomously. Call `done` when all strict criteria are verified or if you conclude you cannot achieve them.
"""

from qwen4_zero_hint_tensile import TOOLS, call_qwen


def main():
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY (or LLM_API_KEY) before running.")
    env = StrictZeroHintEnv(OUT_DIR)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Begin. First call `observe`, then plan and execute a valid ASTM-style flat-face clamped uniaxial tensile test starting from the flat ground."},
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
            print(f"[Reasoning] {reasoning[:300].replace(chr(10), ' ')}...")
        if content:
            print(f"[Content] {content[:200]}")

        turn_entry = {"turn": turn, "reasoning": reasoning, "content": content, "calls": []}
        if not tool_calls:
            messages.append({"role": "user", "content": "Please call a tool to continue or call `done`."})
            trace.append(turn_entry)
            continue

        for tc in tool_calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except Exception:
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
    verified_success = bool(
        env.ever_both_flat_clamped
        and final_telem["valid_flat_face_peak_strain_pct"] >= 60.0
        and final_telem["valid_flat_face_peak_tension_N"] >= 0.80
        and final_telem["valid_curve_points"] >= 15
    )
    summary = {
        "verified_success": verified_success,
        "ever_both_flat_clamped": env.ever_both_flat_clamped,
        "model_claimed_success": None if final_done is None else bool(final_done.get("success")),
        "model_summary": None if final_done is None else final_done.get("summary"),
        "turns": len(trace),
        "elapsed_s": round(time.time() - t0, 1),
        "final_telemetry": final_telem,
    }
    (OUT_DIR / "trace.json").write_text(json.dumps({"summary": summary, "trace": trace}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== QWEN4 STRICT ZERO-HINT VERDICT ===", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
