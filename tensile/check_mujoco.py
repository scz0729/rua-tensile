"""Check the local simulator and show the UR5e at home. No tensile experiment."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from mujoco import studio
from mujoco.studio import app, launch_passive, viewer_protocol
from PIL import Image

ROOT = Path(__file__).resolve().parent
ASSET = ROOT / "T01/assets/ur5e/ur5e.xml"


def arm_scene():
    # Apply lighting and camera defaults in memory, leaving the Menagerie file intact.
    scene = ET.parse(ASSET).getroot()
    scene.find("compiler").set("meshdir", (ASSET.parent / "assets").as_posix())
    scene.append(ET.fromstring('<statistic center="-.045 .19 .32" extent=".81"/>'))
    scene.append(ET.fromstring("""
      <visual>
        <global azimuth="149" elevation="-26" offwidth="1280" offheight="800"/>
        <headlight diffuse=".47 .47 .47" ambient=".38 .38 .38" specular=".2 .2 .2"/>
        <quality offsamples="4" shadowsize="4096"/>
      </visual>"""))
    assets = scene.find("asset")
    assets.append(ET.fromstring("""
      <texture name="floor_tex" type="2d" builtin="checker" mark="edge"
        rgb1=".13 .19 .24" rgb2=".14 .20 .25" markrgb=".21 .29 .34"
        width="512" height="512"/>"""))
    assets.append(ET.fromstring("""
      <material name="floor_mat" texture="floor_tex" texuniform="true"
        texrepeat="3 3" reflectance=".08"/>"""))
    world = scene.find("worldbody")
    world.append(ET.fromstring("""
      <geom type="plane" size="0 0 .01" pos="0 0 -.002" material="floor_mat"
        contype="0" conaffinity="0"/>"""))
    world.append(ET.fromstring("""
      <light pos="1 -.8 1.8" dir="-.6 .55 -1" diffuse=".51 .51 .51" specular=".2 .2 .2"/>"""))
    return scene


def arm_at_home():
    model = mj.MjModel.from_xml_string(ET.tostring(arm_scene(), encoding="unicode"))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    mj.mj_forward(model, data)
    return model, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", action="store_true", help="Open an interactive model viewer")
    parser.add_argument("--check-studio", action="store_true", help="Run a short offscreen Studio check")
    args = parser.parse_args()
    model, data = arm_at_home()
    config = viewer_protocol.ViewerConfig(gfx="opengl", width=1200, height=800)
    plugins = [app.App(), *app.SIM_PLUGINS]
    if args.studio:
        launch_passive.run(config, model=model, data=data, plugins=plugins)
        return

    if not (mj.mj_versionString() == mj.__version__ == studio.__version__):
        raise RuntimeError("Native engine, Python and Studio versions differ")
    if model.nu != 6 or model.njnt != 6:
        raise RuntimeError("Unexpected UR5e asset")
    if args.check_studio:
        offscreen = viewer_protocol.ViewerConfig(gfx="opengl_headless", width=960, height=640)
        with launch_passive.launch(offscreen, plugins=plugins) as viewer:
            viewer.set_model(model, data=data)
            viewer.sync()
            if not viewer.is_running():
                raise RuntimeError("Studio closed unexpectedly")
        # Studio's StepControl can advance the clock during sync.
        print(f"Studio headless sync OK, clock={data.time:g} s before resetting")
        mj.mj_resetDataKeyframe(model, data, model.key("home").id)
        mj.mj_forward(model, data)
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    with mj.Renderer(model, height=800, width=1280) as renderer:
        renderer.update_scene(data, camera=cam)
        frame = renderer.render()
    if frame.shape != (800, 1280, 3) or np.ptp(frame) < 30:
        raise RuntimeError("Unexpected render output")
    out = ROOT / "environment"
    out.mkdir(exist_ok=True)
    Image.fromarray(frame).save(out / "ur5e-home.png")
    steps = 100
    mj.mj_step(model, data, nstep=steps)
    if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            and np.isclose(data.time, steps * model.opt.timestep)
            and not any(w.number for w in data.warning)):
        raise RuntimeError("Invalid dynamics or simulator warning")
    print(json.dumps(dict(engine=mj.mj_versionString(), studio=studio.__version__,
                          model=ASSET.name, joints=model.njnt, mesh_count=model.nmesh,
                          frames="one home pose", steps=steps, seconds=data.time,
                          tensile_test=False), indent=2))


if __name__ == "__main__":
    main()
