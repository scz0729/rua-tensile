"""Build a UR5 (CB series) MJCF arm from the pinned UR description, without ROS."""
from pathlib import Path
from xml.etree import ElementTree as ET
import re
import math
import numpy as np
import mujoco as mj
import yaml
from check_mujoco import arm_scene

ROOT = Path(__file__).resolve().parent / "ur5"
VENDOR = ROOT / "vendor"
MESH = ROOT / "generated"
LINKS = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


class Loader(yaml.SafeLoader):
    pass


Loader.add_constructor("!degrees", lambda loader, n: math.radians(float(n.value)))


def config(name):
    path = VENDOR / "config" / "ur5" / (name + ".yaml")
    return yaml.load(path.read_text(encoding="utf8"), Loader=Loader)


def vec(x):
    return " ".join(f"{v:.15g}" for v in x)


def pose(params):
    # URDF fixed XYZ angles = extrinsic xyz = MuJoCo uppercase XYZ.
    q = np.empty(4)
    rpy = np.array([float(params[i]) for i in ("roll", "pitch", "yaw")])
    mj.mju_euler2Quat(q, rpy, "XYZ")
    return dict(pos=vec(params.get(i, 0) for i in "xyz"), quat=vec(q))


def prepare_visual(name):
    """Convert the vendor's Z-up, metre, indexed triangle COLLADA to OBJ by material."""
    raw = (VENDOR / "meshes/ur5/visual" / (name + ".dae")).read_text(encoding="utf8")
    root = ET.fromstring(re.sub(' xmlns="[^"]+"', '', raw))
    assert root.findtext('asset/up_axis') == 'Z_UP' and float(root.find('asset/unit').get('meter')) == 1
    parts = {}
    for node in root.findall(".//visual_scene/node"):
        matrix = np.fromstring(node.findtext("matrix"), sep=" ").reshape(4, 4)
        key = node.find("instance_geometry").get("url")[1:]
        mesh = root.find(f".//geometry[@id='{key}']/mesh")
        pos = mesh.find("vertices/input[@semantic='POSITION']").get("source")[1:]
        v = np.fromstring(mesh.findtext(f"source[@id='{pos}']/float_array"), sep=" ").reshape(-1, 3)
        v = v @ matrix[:3, :3].T + matrix[:3, 3]
        for tr in mesh.findall("triangles"):
            width = 1 + max(int(a.get("offset")) for a in tr.findall("input"))
            idx = int(tr.find("input[@semantic='VERTEX']").get("offset"))
            f = np.fromstring(tr.findtext("p"), dtype=int, sep=" ").reshape(-1, width)[:, idx]
            group = tr.get("material").split("-")[0].split("_")[0]
            parts.setdefault(group, []).append(v[f])
    MESH.mkdir(exist_ok=True)
    for group, points in parts.items():
        out = MESH / f"{name}_{group}.obj"
        v, f = np.unique(np.concatenate(points), axis=0, return_inverse=True)
        with out.open("w", encoding="ascii", newline="\n") as stream:
            np.savetxt(stream, v, fmt="v %.9g %.9g %.9g")
            np.savetxt(stream, f.reshape(-1, 3) + 1, fmt="f %d %d %d")
    return list(parts)


def build():
    groups = {n: prepare_visual(n.replace('_', '')) for n in ('base', *LINKS)}
    import json
    (MESH / "visuals.json").write_text(json.dumps(groups, indent=2))


def arm_tree():
    import json
    if not (MESH / "visuals.json").exists():
        build()
    groups = json.loads((MESH / "visuals.json").read_text())
    kin = config("default_kinematics")["kinematics"]
    inert = config("physical_parameters")["inertia_parameters"]
    limits = config("joint_limits")["joint_limits"]
    visual = config("visual_parameters")["mesh_files"]
    # Share only lighting, floor and camera defaults. Replace the entire robot.
    t = arm_scene()
    for key in ("default", "keyframe"):
        t.remove(t.find(key))
    t.find("compiler").attrib.pop("meshdir")
    assets, world, acts = t.find("asset"), t.find("worldbody"), t.find("actuator")
    acts.clear()
    world.remove(world.find("body"))
    for e in list(assets):
        if e.tag == "mesh" or "class" in e.attrib:
            assets.remove(e)
    parent = world
    colors = dict(blau=".39 .67 .86", verbindung=".26 .30 .34", Scheibe=".08 .10 .12", Rohr=".8 .84 .87")
    for i, n in enumerate(("base", *LINKS)):
        name = n.replace("_", "")
        if i == 0:
            body = ET.SubElement(world, "body", name="base")
        else:
            body = ET.SubElement(parent, "body", name=n + "_link", **pose(kin[n]))
            joint = JOINTS[i-1] + "_joint"
            lim = limits[joint]
            span = vec([lim["min_position"], lim["max_position"]])
            ET.SubElement(body, "joint", name=joint, axis="0 0 1", range=span, armature="0.1")
            # Position servo gains are simulation assumptions inherited from the old scene.
            gain, damp = (2000, 400) if i <= 3 else (500, 100)
            f = lim["max_effort"]
            ET.SubElement(acts, "position", name=JOINTS[i-1], joint=joint, kp=str(gain), kv=str(damp),
                          ctrlrange=span, forcerange=vec([-f, f]))
            com = inert["center_of_mass"][n + "_cog"]
            diag = inert["tensor"][n]
            ET.SubElement(body, "inertial", **pose({**com, **inert["rotation"][n]}),
                          mass=str(inert[n + "_mass"]), diaginertia=vec(diag[k] for k in ("ixx","iyy","izz")))
        offset = pose(visual[n]["mesh_offset"])
        collision = VENDOR / visual[n]["collision"]["mesh"]["path"]
        ET.SubElement(assets, "mesh", name=name, file=collision.as_posix())
        ET.SubElement(body, "geom", type="mesh", mesh=name, group="3", **offset)
        for g in groups[n]:
            mesh = name + "_" + g
            ET.SubElement(assets, "mesh", name=mesh, file=(MESH / (mesh + ".obj")).as_posix(), inertia="shell")
            ET.SubElement(body, "geom", type="mesh", mesh=mesh, group="2", rgba=colors.get(g, ".65 .68 .7")+" 1",
                          contype="0", conaffinity="0", **offset)
        parent = body
    ET.SubElement(parent, "site", name="attachment_site", size=".001", rgba="0 0 0 0")
    return t


if __name__ == "__main__":
    build()
    print("Generated UR5 meshes in", MESH)
    print("Run ur5_day1.py to validate the two arms.")
