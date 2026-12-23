"""Clean public robotics & physics primitives for from-scratch trajectory generation.
Exposes ONLY the MuJoCo dual-UR5 scene builder, IK/servo, optical camera, and sensor helpers.
Contains ZERO pre-written pickup, regrasp, or tensile trajectories.
"""
import numpy as np
import mujoco as mj
from ur5_gauge_cycle import (
    HOME,
    X_AXIS,
    Y_MID,
    PADS,
    _arm_qpos_indices as arm_qpos_indices,
    _arm_dof_indices as arm_dof_indices,
    _finger_qpos_indices as finger_qpos_indices,
    make_flat_ground_model,
    servo,
    solve_arm_ik,
    _slerp_rot as slerp_rot,
    volumes,
    gauge,
    gripper_pad_forces_world,
    set_gripper_clamp_force,
)
from ur5_day1 import camera, Image, ImageDraw, ff
from a_camera import GaugeCamera, SCALE
from a_observer import measure as optical_measure, fit as fit_modulus
from a_trial import joint_loads
from qwen4_zero_hint_tensile import build_rot


def make_scene(impratio: float = 1000.0, clamp_force_N: float = 2.0):
    """Return (model_with_specimen, empty_arm_model) with standard flat-table dual UR5 physics."""
    m, _ = make_flat_ground_model(ur5=True)
    empty, _ = make_flat_ground_model(ur5=True, with_specimen=False)
    m.opt.impratio = impratio
    set_gripper_clamp_force(m, clamp_force_N)
    return m, empty


__all__ = [
    "np",
    "mj",
    "HOME",
    "X_AXIS",
    "Y_MID",
    "PADS",
    "arm_qpos_indices",
    "arm_dof_indices",
    "finger_qpos_indices",
    "make_scene",
    "servo",
    "solve_arm_ik",
    "slerp_rot",
    "volumes",
    "gauge",
    "gripper_pad_forces_world",
    "set_gripper_clamp_force",
    "camera",
    "Image",
    "ImageDraw",
    "ff",
    "GaugeCamera",
    "SCALE",
    "optical_measure",
    "fit_modulus",
    "joint_loads",
    "build_rot",
]
