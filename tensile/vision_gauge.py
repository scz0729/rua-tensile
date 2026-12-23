"""Camera-based optical extensometer: detects the two orange gauge marks directly from rendered pixels.

Replaces god-view mesh vertex readout with a Sim2Real-compatible image pipeline:
- Fixed optical extensometer camera facing the +X upright surface of the silicone dumbbell.
- Pure RGB/HSV-like orange blob segmentation + connected-component centroids (NumPy only).
- Pinhole focal-plane projection calibrated to the specimen plane (X = X_AXIS + 0.001 m).
- Naturally returns `visible=False, gauge_mm=None` when fewer than 2 marks are detected (occlusion/out-of-frame).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from dual_arm import X_AXIS, Y_MID, Z_AXIS, update_gauge_markers


@dataclass
class VisionMeasurement:
    visible: bool
    gauge_mm: float | None
    centers_px: list[tuple[float, float]]
    n_blobs: int
    mm_per_px: float
    image: np.ndarray | None = None


class OpticalExtensometer:
    """Fixed simulated camera + pixel-level gauge mark tracker."""

    def __init__(
        self,
        model: mj.MjModel,
        width: int = 640,
        height: int = 360,
        cam_distance: float = 0.28,
        pixel_noise_std: float = 0.25,
        rng: np.random.Generator | None = None,
    ):
        self.model = model
        self.width = width
        self.height = height
        self.cam_distance = cam_distance
        self.pixel_noise_std = pixel_noise_std
        self.rng = rng or np.random.default_rng(42)

        self.renderer = mj.Renderer(model, height=height, width=width)
        self.cam = mj.MjvCamera()
        self.cam.type = mj.mjtCamera.mjCAMERA_FREE
        # Face directly along -X from the +X side toward the upright +X specimen surface
        self.cam.lookat[:] = [X_AXIS + 0.001, Y_MID, Z_AXIS]
        self.cam.distance = cam_distance
        self.cam.azimuth = 180.0    # +X side looking toward -X
        self.cam.elevation = 0.0    # level horizontal optical axis

        # Exact pinhole scale at the specimen plane using MuJoCo's vertical fovy (default 45 deg)
        fovy_deg = float(model.vis.global_.fovy)
        self.mm_per_px = (2.0 * cam_distance * math.tan(math.radians(fovy_deg) * 0.5) * 1000.0) / height

    def _find_orange_blobs(self, rgb: np.ndarray) -> list[tuple[float, float, int]]:
        """Segment bright orange gauge marks from RGB image and return [(cx, cy, area), ...]."""
        # Restrict ROI to the central gauge window between the two grippers
        y_lo, y_hi = int(self.height * 0.47), int(self.height * 0.62)
        x_lo, x_hi = int(self.width * 0.25), int(self.width * 0.75)
        roi = rgb[y_lo:y_hi, x_lo:x_hi, :]
        r = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        b = roi[:, :, 2].astype(np.int16)
        # Deep red-orange gauge marker mask
        mask = (r > 100) & (r - g > 50) & (r - b > 70) & (b < 80)
        ys, xs = np.nonzero(mask)
        ys = ys + y_lo
        xs = xs + x_lo
        if len(xs) < 6:
            return []

        # Simple 1D horizontal clustering (two marks are separated along image X / world Y)
        # Sort by x and split wherever there is a gap > 4 pixels
        order = np.argsort(xs)
        xs_s, ys_s = xs[order], ys[order]
        splits = np.where(np.diff(xs_s) > 4)[0] + 1
        groups_x = np.split(xs_s, splits)
        groups_y = np.split(ys_s, splits)

        blobs = []
        for gx, gy in zip(groups_x, groups_y):
            if len(gx) >= 4:
                blobs.append((float(gx.mean()), float(gy.mean()), int(len(gx))))
        # Keep top-2 largest blobs if >2 (e.g., stray specular reflection)
        blobs.sort(key=lambda t: t[2], reverse=True)
        blobs = blobs[:2]
        blobs.sort(key=lambda t: t[0])
        return blobs

    def measure(
        self,
        data: mj.MjData,
        meta: dict,
        occlude_right: bool = False,
        return_image: bool = False,
    ) -> VisionMeasurement:
        update_gauge_markers(self.model, data, meta)
        mj.mj_forward(self.model, data)
        self.renderer.update_scene(data, camera=self.cam)
        rgb = self.renderer.render().copy()

        # Optional physical-like camera occlusion mask (e.g., hand/cable/glare blocking right half)
        if occlude_right:
            rgb[:, self.width // 2 :, :] = 18

        blobs = self._find_orange_blobs(rgb)
        if len(blobs) < 2:
            return VisionMeasurement(
                visible=False,
                gauge_mm=None,
                centers_px=[(b[0], b[1]) for b in blobs],
                n_blobs=len(blobs),
                mm_per_px=self.mm_per_px,
                image=rgb if return_image else None,
            )

        (x1, y1, _), (x2, y2, _) = blobs[0], blobs[1]
        if self.pixel_noise_std > 0:
            x1 += float(self.rng.normal(0.0, self.pixel_noise_std))
            y1 += float(self.rng.normal(0.0, self.pixel_noise_std))
            x2 += float(self.rng.normal(0.0, self.pixel_noise_std))
            y2 += float(self.rng.normal(0.0, self.pixel_noise_std))

        dist_px = math.hypot(x2 - x1, y2 - y1)
        gauge_mm = dist_px * self.mm_per_px

        if return_image:
            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img)
            for cx, cy in ((x1, y1), (x2, y2)):
                draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], outline="#3ee08f", width=2)
                draw.line([(cx - 11, cy), (cx + 11, cy)], fill="#3ee08f", width=1)
                draw.line([(cx, cy - 11), (cx, cy + 11)], fill="#3ee08f", width=1)
            draw.line([(x1, y1), (x2, y2)], fill="#ffb02e", width=2)
            draw.text((12, 10), f"Optical Extensometer: {gauge_mm:.2f} mm ({dist_px:.1f} px)", fill="#e6eef5")
            rgb = np.asarray(img)

        return VisionMeasurement(
            visible=True,
            gauge_mm=float(gauge_mm),
            centers_px=[(x1, y1), (x2, y2)],
            n_blobs=len(blobs),
            mm_per_px=self.mm_per_px,
            image=rgb if return_image else None,
        )


if __name__ == "__main__":
    from dual_arm import build_symmetric_pull_table, interp_pull_cmd, make_dual_arm_model, reset_home

    m_e, _ = make_dual_arm_model(with_specimen=False)
    pulls, u_tab = build_symmetric_pull_table(m_e, max_pull_m=0.120)
    m, meta = make_dual_arm_model(with_specimen=True)
    d = reset_home(m, ctrl_home=u_tab[0], clamp_force_N=7.0)
    ext = OpticalExtensometer(m, pixel_noise_std=0.25)
    g1, g2 = meta["gauge_ids"]
    out = Path(__file__).resolve().parent / "runs" / "vision_check"
    out.mkdir(parents=True, exist_ok=True)

    for k in range(2201):
        t = k * 0.001
        s = np.clip((t - 0.1) / 2.0, 0.0, 1.0)
        d.ctrl[:12] = interp_pull_cmd(pulls, u_tab, 0.095 * s * s * (3 - 2 * s))
        d.ctrl[12:16] = 0.005
        mj.mj_step(m, d)
        if k in (100, 1100, 2100):
            mj.mj_forward(m, d)
            true_mm = float(np.linalg.norm(d.flexvert_xpos[g2] - d.flexvert_xpos[g1]) * 1000.0)
            vm = ext.measure(d, meta, return_image=True)
            err = None if vm.gauge_mm is None else vm.gauge_mm - true_mm
            print(f"t={t:.2f}s  true={true_mm:.2f} mm  vision={vm.gauge_mm} mm  err={None if err is None else round(err, 3)} mm  blobs={vm.n_blobs}")
            if vm.image is not None:
                Image.fromarray(vm.image).save(out / f"ext_{k:04d}.png")
    # Also test occlusion
    vm_occ = ext.measure(d, meta, occlude_right=True)
    print(f"Occluded test -> visible={vm_occ.visible}, gauge_mm={vm_occ.gauge_mm}, blobs={vm_occ.n_blobs}")
