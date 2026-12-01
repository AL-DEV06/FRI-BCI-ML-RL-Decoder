"""Fetch and verify the pinned official RUKA-v2 model, then compile an MJCF."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET


REPOSITORY = "https://github.com/ruka-hand-v2/RUKA-v2"
REVISION = "f19818821c90f985be30ce3ea7b35e5c5db6b7ce"
DEFAULT_ASSETS = Path("third_party/ruka_v2")


def download(destination=DEFAULT_ASSETS):
    """Write only the model and its referenced meshes, checking Git blob hashes."""
    url = f"https://api.github.com/repos/ruka-hand-v2/RUKA-v2/git/trees/{REVISION}?recursive=1"
    with urllib.request.urlopen(url, timeout=60) as response:
        tree = json.load(response)
    entries = [entry for entry in tree["tree"] if entry["type"] == "blob"
               and (entry["path"] == "LICENSE" or entry["path"].startswith("rukav2_sim/assets/"))
               and not entry["path"].endswith(".DS_Store")]
    manifest = []
    for entry in entries:
        relative = entry["path"].removeprefix("rukav2_sim/")
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            content = path.read_bytes()
        else:
            with urllib.request.urlopen(f"https://raw.githubusercontent.com/ruka-hand-v2/RUKA-v2/{REVISION}/{entry['path']}", timeout=60) as response:
                content = response.read()
        blob = b"blob " + str(len(content)).encode() + b"\0" + content
        if hashlib.sha1(blob).hexdigest() != entry["sha"]:
            raise ValueError(f"Asset hash mismatch: {relative}")
        path.write_bytes(content)
        manifest.append({"path": relative, "git_blob": entry["sha"],
                         "sha256": hashlib.sha256(content).hexdigest()})
    (destination / "manifest.json").write_text(json.dumps(
        {"repository": REPOSITORY, "revision": REVISION, "files": manifest}, indent=2)+"\n", encoding="utf-8")
    print(f"Verified {len(manifest)} RUKA-v2 files at {destination}")


def build(destination=DEFAULT_ASSETS):
    import mujoco

    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    if manifest["revision"] != REVISION:
        raise ValueError("The downloaded RUKA model uses a different revision.")
    for entry in manifest["files"]:
        path = destination / entry["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Downloaded asset changed: {path}")
    robot = ET.parse(destination / "assets/robot.urdf").getroot()
    for mesh in robot.findall(".//mesh"):
        mesh.set("filename", str((destination / "assets" / Path(mesh.attrib["filename"]).name).resolve()))
    mujoco_tag = ET.SubElement(robot, "mujoco")
    ET.SubElement(mujoco_tag, "compiler", {"discardvisual": "false", "fusestatic": "false", "balanceinertia": "true"})
    imported = destination / "import.urdf"
    ET.ElementTree(robot).write(imported, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(imported.resolve()))
    compiled = destination / "converted.xml"
    mujoco.mj_saveLastXML(str(compiled), model)
    scene = ET.parse(compiled).getroot()
    option = scene.find("option")
    if option is None:
        option = ET.SubElement(scene, "option")
    option.set("timestep", "0.002")
    option.set("integrator", "implicitfast")
    default = scene.find("default")
    if default is None:
        default = ET.SubElement(scene, "default")
    ET.SubElement(default, "joint", {"damping": "0.02", "armature": "0.001"})
    actuators = ET.SubElement(scene, "actuator")
    for joint in scene.findall(".//worldbody//joint"):
        low, high = joint.attrib["range"].split()
        ET.SubElement(actuators, "position", {"name": joint.attrib["name"] + "_servo",
                      "joint": joint.attrib["name"], "kp": "2", "kv": "0.05",
                      "ctrlrange": low + " " + high, "forcerange": "-1 1"})
    # The first milestone tracks finger poses with an anchored base. Tendon
    # transmission and calibrated collision geometry need separate validation.
    for geom in scene.findall(".//worldbody//geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
    world = scene.find("worldbody")
    ET.SubElement(world, "light", {"pos": "0.3 -0.3 0.6", "dir": "-0.3 0.3 -0.6"})
    model_path = destination / "scene.xml"
    ET.ElementTree(scene).write(model_path, encoding="utf-8")
    final = mujoco.MjModel.from_xml_path(str(model_path.resolve()))
    names = [mujoco.mj_id2name(final, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(final.njnt)]
    (destination / "model_info.json").write_text(json.dumps({"revision": REVISION,
        "mujoco": mujoco.__version__, "joints": names, "nq": final.nq, "nv": final.nv, "nu": final.nu,
        "actuation": "independent joint position servos", "self_collision": False,
        "task": "open/close/hold pose tracking"}, indent=2)+"\n", encoding="utf-8")
    print(f"Compiled RUKA-v2: {final.nq} positions, {final.nu} actuators -> {model_path}")
    return model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if not args.download and not args.build:
        parser.error("Choose --download and/or --build.")
    if args.download:
        download(args.assets)
    if args.build:
        build(args.assets)


if __name__ == "__main__":
    main()
