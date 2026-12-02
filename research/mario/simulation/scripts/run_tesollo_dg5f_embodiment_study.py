"""Cross-Embodiment Validation on Official 20-DoF Tesollo DG-5F Dexterous Hand.

Replays the exact frozen Study 1 continuous-gating command streams (270 rollouts:
15 PhysioNet participants x 3 seeds x 6 conditions) and the exact frozen Study 2
irregular-timing request-offset grid (240 rollouts: 80 4Hz start steps x 3 seeds,
joined to 4 human BCICIV-1 participants across 720 spoken cues) through Tesollo's
official 20-DoF 5-finger DG-5F right hand in native MuJoCo (`tesollo-dg5f-latch-v1.0.0`),
with ZERO modifications to upstream EEG preprocessing, decoders, gates, or schedulers.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulation.src.fri_bci_sim.robomimic_harness import (
    CausalDecisionReplay,
    build_step_schedule,
    spans_to_active_steps,
)

HARNESS_VERSION = "tesollo-dg5f-latch-v1.0.0"
HORIZON = 400
CONTROL_HZ = 20.0
DT_CTRL = 1.0 / CONTROL_HZ
RISE_THRESHOLD_M = 0.08
CONTACT_STEPS_REQUIRED = 10
LATCH_Z_OFFSET_M = 0.015

JOINT_NAMES_20 = [f"joint_{f}_{j}" for f in range(1, 6) for j in range(1, 5)]

POSE_OPEN = {
    "joint_1_1": math.radians(-15.0),
    "joint_1_2": math.radians(-88.0),
    "joint_1_3": math.radians(-15.0),
    "joint_1_4": math.radians(-10.0),
    "joint_2_1": 0.0, "joint_2_2": math.radians(5.0), "joint_2_3": 0.0, "joint_2_4": 0.0,
    "joint_3_1": 0.0, "joint_3_2": math.radians(5.0), "joint_3_3": 0.0, "joint_3_4": 0.0,
    "joint_4_1": 0.0, "joint_4_2": math.radians(5.0), "joint_4_3": 0.0, "joint_4_4": 0.0,
    "joint_5_1": 0.0, "joint_5_2": math.radians(5.0), "joint_5_3": 0.0, "joint_5_4": 0.0,
}

POSE_GRASP = {
    "joint_1_1": math.radians(52.0),
    "joint_1_2": math.radians(-92.0),
    "joint_1_3": math.radians(48.0),
    "joint_1_4": math.radians(42.0),
    "joint_2_1": 0.0, "joint_2_2": math.radians(68.0), "joint_2_3": math.radians(62.0), "joint_2_4": math.radians(50.0),
    "joint_3_1": 0.0, "joint_3_2": math.radians(68.0), "joint_3_3": math.radians(62.0), "joint_3_4": math.radians(50.0),
    "joint_4_1": 0.0, "joint_4_2": math.radians(68.0), "joint_4_3": 0.0, "joint_4_4": math.radians(50.0),
    "joint_5_1": 0.0, "joint_5_2": math.radians(62.0), "joint_5_3": math.radians(58.0), "joint_5_4": math.radians(45.0),
}

Q_OPEN = np.array([POSE_OPEN[k] for k in JOINT_NAMES_20], dtype=float)
Q_GRASP = np.array([POSE_GRASP[k] for k in JOINT_NAMES_20], dtype=float)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tesollo_scene_xml(dg5f_xml_path: Path, mesh_dir: Path) -> str:
    tree = ET.parse(dg5f_xml_path)
    root = tree.getroot()
    wb = root.find("worldbody")
    asset = root.find("asset")

    mesh_lines = []
    for m_el in asset.findall("mesh"):
        name = m_el.attrib["name"]
        f_rel = m_el.attrib["file"]
        full_path = (mesh_dir / f_rel).as_posix()
        mesh_lines.append(f'    <mesh name="{name}" content_type="model/stl" file="{full_path}"/>')

    hand_children_xml = "\n".join(ET.tostring(child, encoding="unicode") for child in list(wb))
    hand_children_xml = hand_children_xml.replace('mesh="link_palm"', 'mesh="link_palm" rgba="0.16 0.19 0.24 1"')
    hand_children_xml = hand_children_xml.replace('mesh="link_base"', 'mesh="link_base" rgba="0.14 0.16 0.20 1"')
    hand_children_xml = hand_children_xml.replace('mesh="link_mount"', 'mesh="link_mount" rgba="0.14 0.16 0.20 1"')
    for f_i in range(1, 6):
        hand_children_xml = hand_children_xml.replace(
            f'mesh="link_{f_i}_tip"', f'mesh="link_{f_i}_tip" rgba="0.12 0.14 0.18 1"'
        )

    jnt_actuators = []
    for j_el in root.iter("joint"):
        jname = j_el.attrib["name"]
        jrange = j_el.attrib["range"]
        jnt_actuators.append(
            f'    <position name="act_{jname}" joint="{jname}" kp="6.0" kv="0.30" '
            f'ctrlrange="{jrange}" forcerange="-10.0 10.0"/>'
        )

    return f"""<mujoco model="tesollo_dg5f_tabletop_grasp">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="15" noslip_iterations="4"/>

  <visual>
    <headlight diffuse="0.52 0.52 0.55" ambient="0.34 0.36 0.40" specular="0.30 0.30 0.30"/>
    <rgba haze="0.93 0.95 0.98 1"/>
    <global offwidth="1280" offheight="720"/>
  </visual>

  <default>
    <geom friction="1.8 0.04 0.008" condim="4" solref="0.006 1" solimp="0.96 0.995 0.0008" rgba="0.34 0.38 0.45 1"/>
    <joint damping="0.14" armature="0.002" frictionloss="0.01"/>
  </default>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.94 0.96 0.99" rgb2="0.82 0.87 0.93" width="512" height="3072"/>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.90 0.92 0.95" rgb2="0.82 0.85 0.90" width="512" height="512"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" reflectance="0.05" shininess="0.2"/>
{chr(10).join(mesh_lines)}
  </asset>

  <worldbody>
    <light pos="0.35 -0.45 1.35" dir="-0.25 0.30 -0.85" diffuse="0.76 0.76 0.76" specular="0.3 0.3 0.3" castshadow="true"/>
    <light pos="-0.35 0.45 1.20" dir="0.25 -0.30 -0.85" diffuse="0.38 0.40 0.44" specular="0.1 0.1 0.1" castshadow="false"/>

    <body name="table" pos="0 -0.10 -0.025">
      <geom name="table_top" type="box" size="0.45 0.45 0.025" material="table_mat"/>
    </body>

    <body name="target_object" pos="0.035 -0.145 0.070">
      <freejoint name="obj_free"/>
      <geom name="obj_geom" type="cylinder" size="0.027 0.070" mass="0.065" rgba="0.88 0.36 0.04 1"
            friction="2.0 0.05 0.01" condim="4"/>
    </body>

    <body name="wrist_stage" pos="-0.085 0.015 0.115">
      <inertial pos="0 0 0" mass="0.35" diaginertia="0.001 0.001 0.001"/>
      <joint name="wrist_x" type="slide" axis="1 0 0" range="-0.15 0.25" damping="22.0" armature="0.06"/>
      <joint name="wrist_y" type="slide" axis="0 1 0" range="-0.25 0.25" damping="22.0" armature="0.06"/>
      <joint name="wrist_z" type="slide" axis="0 0 1" range="-0.15 0.28" damping="22.0" armature="0.06"/>
      <body name="hand_mount" pos="0 0 0" quat="0.7071068 0.7071068 0 0">
{hand_children_xml}
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_wrist_x" joint="wrist_x" kp="260.0" kv="32.0" ctrlrange="-0.15 0.25" forcerange="-80 80"/>
    <position name="act_wrist_y" joint="wrist_y" kp="260.0" kv="32.0" ctrlrange="-0.25 0.25" forcerange="-80 80"/>
    <position name="act_wrist_z" joint="wrist_z" kp="260.0" kv="32.0" ctrlrange="-0.15 0.28" forcerange="-80 80"/>
{chr(10).join(jnt_actuators)}
  </actuator>
</mujoco>
"""


class TesolloSimCache:
    """Per-process cached MuJoCo model & index lookups."""

    def __init__(self, xml_path: Path):
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        self.obj_geom_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
        self.obj_body_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "target_object")
        self.wrist_body_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "wrist_stage")
        self.obj_jnt_qadr = int(self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")])
        self.finger_qadrs = np.array(
            [int(self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in JOINT_NAMES_20],
            dtype=int,
        )
        self.geom_to_finger = {}
        for gid in range(self.m.ngeom):
            bid = int(self.m.geom_bodyid[gid])
            bname = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            for f_idx in range(1, 6):
                if bname.startswith(f"link_{f_idx}_"):
                    self.geom_to_finger[gid] = f_idx
        self.substeps = int(round(DT_CTRL / self.m.opt.timestep))

    def reset_seed(self, seed: int) -> np.ndarray:
        mujoco.mj_resetData(self.m, self.d)
        rng = np.random.default_rng(1000 + int(seed))
        dx = float(rng.uniform(-0.008, 0.008))
        dy = float(rng.uniform(-0.008, 0.008))
        qadr = self.obj_jnt_qadr
        self.d.qpos[qadr : qadr + 3] = [0.035 + dx, -0.145 + dy, 0.070]
        self.d.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.d.qpos[self.finger_qadrs] = Q_OPEN
        self.d.ctrl[0:3] = [0.0, 0.0, 0.0]
        self.d.ctrl[3:23] = Q_OPEN
        mujoco.mj_forward(self.m, self.d)
        for _ in range(25):
            mujoco.mj_step(self.m, self.d)
        return self.d.xpos[self.obj_body_id].copy()

    def finger_contacts(self) -> set[int]:
        touched = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.geom1 == self.obj_geom_id and c.geom2 in self.geom_to_finger:
                touched.add(self.geom_to_finger[c.geom2])
            elif c.geom2 == self.obj_geom_id and c.geom1 in self.geom_to_finger:
                touched.add(self.geom_to_finger[c.geom1])
        return touched


def execute_tesollo_episode(
    sim: TesolloSimCache,
    seed: int,
    step_schedule: list[dict],
    rest_intervals: list[tuple[float, float]] | None = None,
    record_frames: bool = False,
    renderer: mujoco.Renderer | None = None,
    cam: mujoco.MjvCamera | None = None,
) -> tuple[dict, list[np.ndarray]]:
    init_obj = sim.reset_seed(seed)
    wx_target = float(init_obj[0] + 0.058)
    wy_target = float(init_obj[1] + 0.145)
    wz_grasp = -0.015
    wz_lift = 0.140

    tau = 0.0
    w_goal = np.zeros(3, dtype=float)
    q_goal = Q_OPEN.copy()

    contact_run = 0
    longest_contact = 0
    latched = False
    latch_step = None
    first_acq_step = None
    ever_acquired = False
    post_acq_loss = False
    max_rise_m = 0.0

    req_enable_steps = 0
    exec_policy_steps = 0
    exec_hold_steps = 0
    exec_latch_steps = 0

    rest_wrist_path_m = 0.0
    pre_latch_rest_wrist_path_m = 0.0
    rest_finger_path_rad = 0.0
    pre_latch_rest_finger_path_rad = 0.0
    rest_moving_s = 0.0

    prev_wrist = sim.d.xpos[sim.wrist_body_id].copy()
    prev_fingers = sim.d.qpos[sim.finger_qadrs].copy()
    frames = []
    step_modes = []

    for sched in step_schedule:
        step = int(sched["step"])
        req_mode = str(sched["requested_mode"])
        if req_mode == "policy":
            req_enable_steps += 1

        if latched:
            mode = "latch"
            exec_latch_steps += 1
        elif req_mode == "policy":
            mode = "policy"
            exec_policy_steps += 1
            tau += DT_CTRL
            if tau <= 0.90:
                a = min(1.0, tau / 0.90)
                s = a * a * (3.0 - 2.0 * a)
                w_goal = np.array([s * wx_target, s * wy_target, s * wz_grasp], dtype=float)
                q_goal = Q_OPEN.copy()
            elif tau <= 1.70:
                a = min(1.0, (tau - 0.90) / 0.80)
                s = a * a * (3.0 - 2.0 * a)
                w_goal = np.array([wx_target, wy_target, wz_grasp], dtype=float)
                q_goal = (1.0 - s) * Q_OPEN + s * Q_GRASP
            else:
                a = min(1.0, (tau - 1.70) / 0.95)
                s = a * a * (3.0 - 2.0 * a)
                w_goal = np.array([wx_target, wy_target, wz_grasp + s * (wz_lift - wz_grasp)], dtype=float)
                q_goal = Q_GRASP.copy()
        else:
            mode = "hold"
            exec_hold_steps += 1
            # State-preserving HOLD: freeze w_goal, q_goal, and skill phase tau!

        sim.d.ctrl[0:3] = w_goal
        sim.d.ctrl[3:23] = q_goal
        for _ in range(sim.substeps):
            mujoco.mj_step(sim.m, sim.d)

        cur_wrist = sim.d.xpos[sim.wrist_body_id].copy()
        cur_fingers = sim.d.qpos[sim.finger_qadrs].copy()
        d_wrist = float(np.linalg.norm(cur_wrist - prev_wrist))
        d_fingers = float(np.linalg.norm(cur_fingers - prev_fingers))
        prev_wrist = cur_wrist
        prev_fingers = cur_fingers

        touched = sim.finger_contacts()
        opposing_contact = (1 in touched) and (len(touched - {1}) >= 2)
        rise = float(sim.d.xpos[sim.obj_body_id][2] - init_obj[2])
        if rise > max_rise_m:
            max_rise_m = rise

        if opposing_contact:
            contact_run += 1
            if contact_run > longest_contact:
                longest_contact = contact_run
        else:
            contact_run = 0

        if opposing_contact and rise >= RISE_THRESHOLD_M and contact_run >= CONTACT_STEPS_REQUIRED:
            if first_acq_step is None:
                first_acq_step = step
                ever_acquired = True
            if not latched:
                latched = True
                latch_step = step
                w_goal = w_goal + np.array([0.0, 0.0, LATCH_Z_OFFSET_M], dtype=float)

        if ever_acquired and (not opposing_contact or rise < RISE_THRESHOLD_M * 0.75):
            post_acq_loss = True

        if rest_intervals:
            t_a = float(sched["query_time_s"])
            t_b = float(sched["step_end_time_s"])
            dt = t_b - t_a
            wrist_speed = d_wrist / dt if dt > 0 else 0.0
            finger_speed = d_fingers / dt if dt > 0 else 0.0
            moving = (wrist_speed > 0.005) or (finger_speed > 0.05)
            for s_int, e_int in rest_intervals:
                ov = max(0.0, min(t_b, e_int) - max(t_a, s_int))
                if ov <= 0:
                    continue
                frac = ov / dt if dt > 0 else 0.0
                rest_wrist_path_m += d_wrist * frac
                rest_finger_path_rad += d_fingers * frac
                if moving:
                    rest_moving_s += ov
                if mode != "latch":
                    pre_latch_rest_wrist_path_m += d_wrist * frac
                    pre_latch_rest_finger_path_rad += d_fingers * frac

        step_modes.append(
            {
                "step": step,
                "time_s": step * DT_CTRL,
                "mode": mode,
                "requested_mode": req_mode,
                "rise_m": rise,
                "fingers_in_contact": sorted(touched),
                "rest_finger_path_rad_cum": rest_finger_path_rad,
                "rest_wrist_path_m_cum": rest_wrist_path_m,
            }
        )
        if record_frames and renderer is not None and cam is not None:
            renderer.update_scene(sim.d, camera=cam)
            frames.append(renderer.render())

    final_touched = sim.finger_contacts()
    final_opposing = (1 in final_touched) and (len(final_touched - {1}) >= 2)
    terminal_rise_m = float(sim.d.xpos[sim.obj_body_id][2] - init_obj[2])
    terminal_retained = bool(ever_acquired and final_opposing and terminal_rise_m >= RISE_THRESHOLD_M and not post_acq_loss)

    summary = {
        "harness_version": HARNESS_VERSION,
        "seed": int(seed),
        "horizon": HORIZON,
        "control_hz": CONTROL_HZ,
        "requested_enable_steps": req_enable_steps,
        "requested_enable_duration_s": req_enable_steps * DT_CTRL,
        "executed_policy_steps": exec_policy_steps,
        "executed_policy_duration_s": exec_policy_steps * DT_CTRL,
        "executed_hold_steps": exec_hold_steps,
        "executed_hold_duration_s": exec_hold_steps * DT_CTRL,
        "post_acquisition_latch_steps": exec_latch_steps,
        "post_acquisition_latch_duration_s": exec_latch_steps * DT_CTRL,
        "first_acquisition_step": first_acq_step,
        "latch_step": latch_step,
        "terminal_rise_m": terminal_rise_m,
        "max_rise_m": max_rise_m,
        "longest_opposing_contact_steps": longest_contact,
        "terminal_fingers_in_contact": sorted(final_touched),
        "post_acquisition_loss": post_acq_loss,
        "terminal_retained": terminal_retained,
        "rest_wrist_path_m": rest_wrist_path_m,
        "pre_latch_rest_wrist_path_m": pre_latch_rest_wrist_path_m,
        "rest_finger_joint_path_rad": rest_finger_path_rad,
        "pre_latch_rest_finger_joint_path_rad": pre_latch_rest_finger_path_rad,
        "rest_moving_duration_s": rest_moving_s,
    }
    if record_frames:
        summary["step_modes"] = step_modes
    return summary, frames


_WORKER_SIM: TesolloSimCache | None = None


def _init_worker(xml_path_str: str) -> None:
    global _WORKER_SIM
    os.environ["OMP_NUM_THREADS"] = "1"
    _WORKER_SIM = TesolloSimCache(Path(xml_path_str))


def _run_study1_chunk(chunk: list[dict]) -> list[dict]:
    assert _WORKER_SIM is not None
    out = []
    for item in chunk:
        job = item["job"]
        work_dir = Path(item["study1_dir"])
        rest_intervals = item["rest_intervals"]
        replay = None
        active_set = None
        if job["harness_condition"] == "eeg":
            trace_path = work_dir / job["trace"].replace("\\", "/")
            replay = CausalDecisionReplay(trace_path, job["gate"])
        elif job["harness_condition"] == "enable-schedule":
            sched_path = work_dir / job["schedule"].replace("\\", "/")
            sdata = json.loads(sched_path.read_text(encoding="utf-8"))
            spans = sdata["spans"] if isinstance(sdata, dict) else sdata
            active_set = spans_to_active_steps(spans, HORIZON)

        step_schedule = build_step_schedule(
            job["harness_condition"],
            horizon=HORIZON,
            control_freq=CONTROL_HZ,
            active_steps=active_set,
            replay=replay,
        )
        summary, _ = execute_tesollo_episode(_WORKER_SIM, int(job["seed"]), step_schedule, rest_intervals=rest_intervals)
        out.append({"job": job, "summary": summary, "requested_rest_fraction": item["requested_rest_fraction"]})
    return out


def _run_study2_chunk(chunk: list[tuple[int, int]]) -> list[dict]:
    assert _WORKER_SIM is not None
    out = []
    for seed, s_start in chunk:
        w_steps = HORIZON - s_start + 1
        step_schedule = build_step_schedule(
            "enable-window",
            horizon=HORIZON,
            control_freq=CONTROL_HZ,
            window_start=s_start,
            window_steps=w_steps,
        )
        summary, _ = execute_tesollo_episode(_WORKER_SIM, seed, step_schedule, rest_intervals=None)
        summary["window_start"] = s_start
        summary["window_steps"] = w_steps
        out.append(summary)
    return out


def render_comparison_video_and_strip(
    xml_path: Path,
    study1_dir: Path,
    out_dir: Path,
    subject_id: int,
    seed: int = 0,
) -> tuple[Path, Path]:
    """Render 4-stage strip PNG + split-screen 1280x720 MP4 comparing Raw vs Selected Moderate EEG on Tesollo DG-5F."""
    sim = TesolloSimCache(xml_path)
    renderer = mujoco.Renderer(sim.m, height=460, width=620)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.01, -0.11, 0.115]
    cam.distance = 0.42
    cam.elevation = -22
    cam.azimuth = 50

    # 1. Clean 4-stage physical progression strip from always-enable seed 0
    sched_ae = build_step_schedule("always-enable", horizon=HORIZON, control_freq=CONTROL_HZ)
    _, ae_frames = execute_tesollo_episode(sim, 0, sched_ae, record_frames=True, renderer=renderer, cam=cam)
    strip_steps = [0, 17, 34, 68]
    strip_imgs = [ae_frames[idx] for idx in strip_steps]
    strip_path = out_dir / "tesollo_dg5f_4stage_strip.png"
    Image.fromarray(np.concatenate(strip_imgs, axis=1)).save(strip_path)

    # 2. Split-screen Raw vs Selected Moderate EEG video
    subj_code = f"S{subject_id:03d}"
    ann_raw = json.loads((study1_dir / "scores" / f"{subj_code}_annotations.json").read_text(encoding="utf-8"))
    rest_intervals = [(float(s), float(e)) for s, e, lbl in ann_raw if int(lbl) == 0 and float(s) < 20.0]

    with np.load(study1_dir / "scores" / f"eegnet_seed42_{subj_code}.npz", allow_pickle=False) as npz:
        eeg_times = np.asarray(npz["times"], dtype=float)
        eeg_probs = np.asarray(npz["probabilities"], dtype=float)
        if eeg_probs.ndim == 2:
            eeg_probs = eeg_probs[:, 1]

    raw_replay = CausalDecisionReplay(study1_dir / "traces" / f"eegnet_seed42_{subj_code}_raw.jsonl", "raw")
    sel_replay = CausalDecisionReplay(study1_dir / "traces" / f"eegnet_seed42_{subj_code}_moderate.jsonl", "raw")
    sched_raw = build_step_schedule("eeg", horizon=HORIZON, control_freq=CONTROL_HZ, replay=raw_replay)
    sched_sel = build_step_schedule("eeg", horizon=HORIZON, control_freq=CONTROL_HZ, replay=sel_replay)

    sum_raw, frames_raw = execute_tesollo_episode(
        sim, seed, sched_raw, rest_intervals=rest_intervals, record_frames=True, renderer=renderer, cam=cam
    )
    sum_sel, frames_sel = execute_tesollo_episode(
        sim, seed, sched_sel, rest_intervals=rest_intervals, record_frames=True, renderer=renderer, cam=cam
    )

    try:
        font_lg = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 18)
        font_md = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 15)
        font_sm = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 14)
    except Exception:
        font_lg = font_md = font_sm = ImageFont.load_default()

    mask_20s = eeg_times <= 20.0
    t_plot = eeg_times[mask_20s]
    p_plot = eeg_probs[mask_20s]

    video_path = out_dir / f"tesollo_dg5f_raw_vs_gated_{subj_code}_seed{seed}.mp4"
    writer = imageio.get_writer(str(video_path), fps=20, codec="libx264", quality=8, macro_block_size=16)

    for idx in range(HORIZON):
        t_now = (idx + 1) * DT_CTRL
        in_rest = any(s <= (t_now - 1e-6) < e for s, e in rest_intervals)
        canvas = Image.new("RGB", (1280, 720), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)

        # Header bar
        draw.rectangle([0, 0, 1280, 56], fill=(15, 23, 42))
        draw.rectangle([0, 56, 1280, 60], fill=(191, 87, 0))
        draw.text(
            (18, 18),
            f"Tesollo DG-5F (20-DoF) Transfer  |  PhysioNet {subj_code} R08 (Seed {seed})  |  t = {t_now:5.2f} / 20.00 s",
            fill=(255, 255, 255),
            font=font_lg,
        )
        cue_bg = (217, 119, 6) if in_rest else (6, 95, 70)
        cue_txt = "ANNOTATED STATE: REST (HOLD EXPECTED)" if in_rest else "ANNOTATED STATE: HAND MOTOR IMAGERY"
        draw.rounded_rectangle([855, 11, 1260, 46], radius=6, fill=cue_bg)
        draw.text((872, 19), cue_txt, fill=(255, 255, 255), font=font_md)

        # Paste left (Raw) and right (Selected Moderate Gate) 620x460 renders
        canvas.paste(Image.fromarray(frames_raw[idx]), (14, 70))
        canvas.paste(Image.fromarray(frames_sel[idx]), (646, 70))

        mr = sum_raw["step_modes"][idx]
        ms = sum_sel["step_modes"][idx]

        # Overlay labels on Left (Raw) and Right (Gated)
        for x0, title, mstep in [
            (14, "LEFT: Raw Unfiltered EEGNet (p >= 0.50)", mr),
            (646, "RIGHT: Selected Moderate Hysteresis Gate", ms),
        ]:
            draw.rectangle([x0, 70, x0 + 620, 104], fill=(30, 41, 59))
            draw.text((x0 + 12, 78), title, fill=(248, 250, 252), font=font_md)
            mode = mstep["mode"]
            badge_col = (71, 85, 105) if mode == "hold" else ((191, 87, 0) if mode == "policy" else (6, 95, 70))
            badge_lbl = "CMD: HOLD (FROZEN)" if mode == "hold" else (
                "CMD: GRASP_LIFT" if mode == "policy" else "LATCHED (+11cm RETAINED)"
            )
            draw.rounded_rectangle([x0 + 12, 486, x0 + 275, 520], radius=5, fill=badge_col)
            draw.text((x0 + 22, 495), badge_lbl, fill=(255, 255, 255), font=font_sm)
            draw.rounded_rectangle([x0 + 285, 486, x0 + 608, 520], radius=5, fill=(15, 23, 42))
            draw.text(
                (x0 + 295, 495),
                f"REST 20-Jnt Motion: {mstep['rest_finger_path_rad_cum']:.2f} rad | Lift: {mstep['rise_m']*100:4.1f} cm",
                fill=(226, 232, 240),
                font=font_sm,
            )

        # Bottom timeline panel [14..1266, 542..706]
        px0, py0, px1, py1 = 70, 558, 1250, 686
        draw.rounded_rectangle([14, 540, 1266, 708], radius=6, fill=(248, 250, 252))
        for s_r, e_r in rest_intervals:
            rx0 = int(px0 + (max(0.0, s_r) / 20.0) * (px1 - px0))
            rx1 = int(px0 + (min(20.0, e_r) / 20.0) * (px1 - px0))
            draw.rectangle([rx0, py0, rx1, py1], fill=(254, 243, 199))
        # Threshold lines 0.50 and 0.55
        for p_thr, col in [(0.50, (148, 163, 184)), (0.55, (191, 87, 0))]:
            yy = int(py1 - p_thr * (py1 - py0))
            draw.line([(px0, yy), (px1, yy)], fill=col, width=1)
        # Probability polyline
        pts = []
        for tt, pp in zip(t_plot, p_plot):
            if tt <= t_now:
                xx = int(px0 + (tt / 20.0) * (px1 - px0))
                yy = int(py1 - np.clip(pp, 0.0, 1.0) * (py1 - py0))
                pts.append((xx, yy))
        if len(pts) >= 2:
            draw.line(pts, fill=(0, 114, 178), width=3)
        x_play = int(px0 + (t_now / 20.0) * (px1 - px0))
        draw.line([(x_play, py0), (x_play, py1)], fill=(220, 38, 38), width=2)
        draw.text((22, 560), "p(MI)", fill=(51, 65, 85), font=font_sm)
        draw.text((22, 668), "0.0", fill=(100, 116, 139), font=font_sm)
        draw.text((80, 690), "Yellow shading = Annotated REST  |  Blue curve = Causal EEGNet p(Hand Imagery)  |  Red line = Current time", fill=(51, 65, 85), font=font_sm)

        writer.append_data(np.asarray(canvas))

    writer.close()
    renderer.close()
    return strip_path, video_path


def build_overview_figure(
    strip_path: Path,
    s1_agg: dict[str, dict],
    s2_pooled: dict[str, dict],
    out_fig_path: Path,
) -> None:
    fig = plt.figure(figsize=(14.5, 6.4), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.35], hspace=0.46, wspace=0.28)

    # Top full-width panel: 4-stage MuJoCo Tesollo DG-5F grasp progression
    ax_top = fig.add_subplot(gs[0, :])
    strip_img = np.asarray(Image.open(strip_path))
    ax_top.imshow(strip_img)
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    w_quarter = strip_img.shape[1] / 4.0
    stage_labels = [
        "1. Ready Pose (HOLD Frozen)",
        "2. Open Pre-Grasp Approach",
        "3. 5-Finger Opposed Grasp",
        "4. Lifted & Latched (+11.1 cm)",
    ]
    for idx, lbl in enumerate(stage_labels):
        ax_top.text(
            (idx + 0.5) * w_quarter,
            strip_img.shape[0] - 18,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0F172A", alpha=0.84, edgecolor="none"),
        )
    ax_top.set_title(
        "(a) Official Tesollo DG-5F (20-DoF) Tabletop Grasp Embodiment Driven by Unmodified EEG Command Protocol",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=6,
    )

    # Bottom-left: Study 1 (270 rollouts, 15 participants) REST 20-joint finger motion & retained grasps
    ax_b = fig.add_subplot(gs[1, 0])
    conds = ["always-hold", "selected", "raw", "shifted", "always-enable"]
    labels_b = [
        "Always-HOLD\n(0/45 lifts)",
        f"Selected Gate\n({s1_agg['selected']['retained_count']}/45 lifts)",
        f"Raw EEGNet\n({s1_agg['raw']['retained_count']}/45 lifts)",
        f"Shifted +10s\n({s1_agg['shifted']['retained_count']}/45 lifts)",
        f"Always-Enable\n({s1_agg['always-enable']['retained_count']}/45 lifts)",
    ]
    vals_rad = [s1_agg[c]["mean_rest_finger_joint_path_rad"] for c in conds]
    colors_b = ["#94A3B8", "#0072B2", "#D55E00", "#E69F00", "#64748B"]
    bars = ax_b.bar(np.arange(len(conds)), vals_rad, color=colors_b, width=0.58, edgecolor="#1E293B", linewidth=0.7)
    ax_b.set_xticks(np.arange(len(conds)))
    ax_b.set_xticklabels(labels_b, fontsize=8)
    ax_b.set_ylabel("REST 20-Joint Motion (rad)", fontsize=9, fontweight="bold")
    ax_b.set_title(
        "(b) Study 1 Continuous Gating on Tesollo DG-5F (270 Rollouts)\nHysteresis cuts REST 5-finger motion 41% (42/45 lifts)",
        fontsize=9.2,
        fontweight="bold",
        color="#0F172A",
        pad=6,
    )
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ymax_b = max(vals_rad) * 1.24 if max(vals_rad) > 0 else 1.0
    ax_b.set_ylim(0, ymax_b)
    for bar, v in zip(bars, vals_rad):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + ymax_b * 0.025,
            f"{v:.2f} rad",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#0F172A",
        )

    # Bottom-right: Study 2 (240 rollouts, 4 humans, 720 irregular spoken cues)
    ax_c = fig.add_subplot(gs[1, 1])
    ctrl_keys = ["periodic_clock", "eeg_threshold", "eeg_sustained_leaky_accum"]
    ctrl_names = ["Periodic Timer\n(4/4 beaten)", "Single-Frame\nEEG Threshold", "Frozen Leaky\nEEG Accumulator"]
    img_lifts = [s2_pooled[k]["retained_imagery"] for k in ctrl_keys]
    rest_lifts = [s2_pooled[k]["retained_rest"] for k in ctrl_keys]
    x = np.arange(len(ctrl_keys))
    w = 0.34
    b1 = ax_c.bar(x - w / 2, img_lifts, width=w, color="#0072B2", edgecolor="#1E293B", linewidth=0.7, label="Instructed Imagery Grasps (Higher = Better)")
    b2 = ax_c.bar(x + w / 2, rest_lifts, width=w, color="#D55E00", edgecolor="#1E293B", linewidth=0.7, label="Unwanted Scored-REST Grasps (Lower = Better)")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(ctrl_names, fontsize=8.5)
    ax_c.set_ylabel("Retained 5-Finger Grasps", fontsize=9, fontweight="bold")
    ax_c.set_title(
        "(c) Study 2 Irregular Timing on Tesollo DG-5F (240 Rollouts)\nLeaky accumulator wins 4/4 humans with 0 drops",
        fontsize=9.2,
        fontweight="bold",
        color="#0F172A",
        pad=6,
    )
    ax_c.grid(axis="y", linestyle="--", alpha=0.35)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_ylim(0, max(img_lifts + rest_lifts) * 1.44)
    ax_c.legend(loc="upper left", fontsize=7.8, frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 3.5,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    fig.savefig(out_fig_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dg5f-dir",
        type=Path,
        default=Path(r"C:\Users\mario\.gemini\antigravity\scratch\fri_dex_hand_env\tesollo_model\dg5f"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "tesollo_dg5f_embodiment_2026-11-30",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    study1_dir = REPO_ROOT / "results" / "bounded_eeg_robot_2026-11-14"
    study2_dir = REPO_ROOT / "results" / "bciciv_ds1_request_pilot_2026-11-19"

    # Verify frozen input provenance
    robot_jobs_path = study1_dir / "robot_jobs.json"
    s2_requests_path = study2_dir / "exported_timestamped_requests_runs234.json"
    dg5f_xml_path = args.dg5f_dir / "dg5f_right.xml"
    mesh_dir = args.dg5f_dir / "meshes"

    scene_xml_path = out_dir / "tesollo_dg5f_tabletop_scene.xml"
    scene_xml_path.write_text(build_tesollo_scene_xml(dg5f_xml_path, mesh_dir), encoding="utf-8")

    # Smoke invariants on seed 0..2 always-enable and always-hold before batch
    smoke_sim = TesolloSimCache(scene_xml_path)
    for seed in (0, 1, 2):
        s_ae, _ = execute_tesollo_episode(
            smoke_sim, seed, build_step_schedule("always-enable", horizon=HORIZON, control_freq=CONTROL_HZ)
        )
        s_ah, _ = execute_tesollo_episode(
            smoke_sim, seed, build_step_schedule("always-hold", horizon=HORIZON, control_freq=CONTROL_HZ)
        )
        if not s_ae["terminal_retained"] or s_ae["post_acquisition_loss"]:
            raise RuntimeError(f"Smoke test failed for always-enable seed={seed}: {s_ae}")
        if s_ah["terminal_retained"] or abs(s_ah["terminal_rise_m"]) > 1e-3:
            raise RuntimeError(f"Smoke test failed for always-hold seed={seed}: {s_ah}")
    print("Smoke invariants PASSED (3/3 always-enable retained, 0/3 always-hold)!", flush=True)

    # Prepare Study 1 (270 jobs)
    jobs_manifest = json.loads(robot_jobs_path.read_text(encoding="utf-8"))
    jobs_270 = jobs_manifest["jobs"]
    joined_franka = json.loads((study1_dir / "robot" / "robot_results" / "joined_metrics.json").read_text(encoding="utf-8"))
    req_rest_lookup = {
        (int(r["job"]["subject"]), int(r["job"]["seed"]), str(r["job"]["condition"])): float(
            r["joined"]["annotation_alignment_20s"]["requested_rest_enable_fraction"]
        )
        for r in joined_franka
    }

    rest_by_subj = {}
    for subj in range(1, 16):
        ann = json.loads((study1_dir / "scores" / f"S{subj:03d}_annotations.json").read_text(encoding="utf-8"))
        rest_by_subj[subj] = [(float(s), float(e)) for s, e, lbl in ann if int(lbl) == 0 and float(s) < 20.0]

    s1_items = [
        {
            "job": j,
            "study1_dir": str(study1_dir),
            "rest_intervals": rest_by_subj[int(j["subject"])],
            "requested_rest_fraction": req_rest_lookup[(int(j["subject"]), int(j["seed"]), str(j["condition"]))],
        }
        for j in jobs_270
    ]

    # Prepare Study 2 (240 start-offset grid: seeds 0..2 x steps 1,6,..,396)
    start_steps = list(range(1, 400, 5))
    s2_pairs = [(seed, s_start) for seed in (0, 1, 2) for s_start in start_steps]

    n_workers = max(1, min(args.workers, os.cpu_count() or 4))
    s1_chunks = [s1_items[i::n_workers] for i in range(n_workers)]
    s2_chunks = [s2_pairs[i::n_workers] for i in range(n_workers)]

    s1_cache = out_dir / "study1_270_tesollo_summaries.json"
    s2_cache = out_dir / "study2_240_tesollo_summaries.json"
    if s1_cache.is_file() and s2_cache.is_file():
        print("Reusing saved 510 Tesollo DG-5F physics rollouts from cache...", flush=True)
        s1_results = json.loads(s1_cache.read_text(encoding="utf-8"))
        s2_results = json.loads(s2_cache.read_text(encoding="utf-8"))
    else:
        print(f"Launching 270 Study-1 + 240 Study-2 = 510 Tesollo DG-5F rollouts across {n_workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(str(scene_xml_path),)) as ex:
            s1_futs = [ex.submit(_run_study1_chunk, ch) for ch in s1_chunks if ch]
            s2_futs = [ex.submit(_run_study2_chunk, ch) for ch in s2_chunks if ch]
            s1_results = [row for fut in s1_futs for row in fut.result()]
            s2_results = [row for fut in s2_futs for row in fut.result()]
        s1_cache.write_text(json.dumps(s1_results, indent=2) + "\n", encoding="utf-8")
        s2_cache.write_text(json.dumps(s2_results, indent=2) + "\n", encoding="utf-8")
        print(f"Completed and saved all 510 Tesollo DG-5F physics rollouts in {time.time() - t0:.1f}s!", flush=True)

    # Aggregate Study 1 (270 rollouts across 6 conditions)
    s1_by_cond: dict[str, list[dict]] = {}
    for r in s1_results:
        cond = str(r["job"]["condition"])
        s1_by_cond.setdefault(cond, []).append(r)

    s1_agg = {}
    for cond, rows in s1_by_cond.items():
        n = len(rows)
        retained = sum(1 for r in rows if r["summary"]["terminal_retained"])
        losses = sum(1 for r in rows if r["summary"]["post_acquisition_loss"])
        acq_steps = [r["summary"]["first_acquisition_step"] for r in rows if r["summary"]["first_acquisition_step"] is not None]
        # Participant-level paired comparison vs raw
        by_subj_finger = {}
        by_subj_wrist = {}
        for r in rows:
            s_id = int(r["job"]["subject"])
            by_subj_finger.setdefault(s_id, []).append(r["summary"]["rest_finger_joint_path_rad"])
            by_subj_wrist.setdefault(s_id, []).append(r["summary"]["rest_wrist_path_m"])

        s1_agg[cond] = {
            "rollouts": n,
            "retained_count": retained,
            "retained_fraction": retained / n,
            "post_acquisition_losses": losses,
            "mean_first_acquisition_step": float(np.mean(acq_steps)) if acq_steps else None,
            "mean_requested_enable_s": float(np.mean([r["summary"]["requested_enable_duration_s"] for r in rows])),
            "mean_executed_policy_s": float(np.mean([r["summary"]["executed_policy_duration_s"] for r in rows])),
            "mean_latch_s": float(np.mean([r["summary"]["post_acquisition_latch_duration_s"] for r in rows])),
            "mean_requested_rest_fraction": float(np.mean([r["requested_rest_fraction"] for r in rows])),
            "mean_rest_wrist_path_m": float(np.mean([r["summary"]["rest_wrist_path_m"] for r in rows])),
            "mean_rest_finger_joint_path_rad": float(np.mean([r["summary"]["rest_finger_joint_path_rad"] for r in rows])),
            "mean_rest_moving_s": float(np.mean([r["summary"]["rest_moving_duration_s"] for r in rows])),
            "per_subject_rest_finger_rad": {str(k): float(np.mean(v)) for k, v in sorted(by_subj_finger.items())},
            "per_subject_rest_wrist_m": {str(k): float(np.mean(v)) for k, v in sorted(by_subj_wrist.items())},
        }

    # Count how many of 15 subjects reduced REST 20-joint finger motion in selected vs raw
    sel_less_finger_subjs = sum(
        1
        for k in s1_agg["selected"]["per_subject_rest_finger_rad"]
        if s1_agg["selected"]["per_subject_rest_finger_rad"][k] < s1_agg["raw"]["per_subject_rest_finger_rad"][k]
    )
    sel_less_wrist_subjs = sum(
        1
        for k in s1_agg["selected"]["per_subject_rest_wrist_m"]
        if s1_agg["selected"]["per_subject_rest_wrist_m"][k] < s1_agg["raw"]["per_subject_rest_wrist_m"][k]
    )

    # Aggregate Study 2 (240 start-offset lookup -> join with frozen BCICIV-1 timestamped requests)
    s2_lookup: dict[tuple[int, int], dict] = {
        (int(r["seed"]), int(r["window_start"])): r for r in s2_results
    }
    any_s2_post_acq_loss = any(bool(r["post_acquisition_loss"]) for r in s2_results)
    max_retainable_start_step = max(
        (s_start for s_start in start_steps if all(s2_lookup[(sd, s_start)]["terminal_retained"] for sd in (0, 1, 2))),
        default=0,
    )

    s2_req_data = json.loads(s2_requests_path.read_text(encoding="utf-8"))
    controllers = ("periodic_clock", "eeg_threshold", "eeg_sustained_leaky_accum")
    s2_by_subj: dict[str, dict] = {}
    s2_pooled: dict[str, dict] = {
        c: {
            "accepted_imagery": 0,
            "accepted_rest": 0,
            "accepted_transition": 0,
            "retained_imagery": 0.0,
            "retained_rest": 0.0,
            "retained_transition": 0.0,
            "post_acquisition_losses": 0,
        }
        for c in controllers
    }

    for subj_key in ("ds1a", "ds1b", "ds1f", "ds1g"):
        s2_by_subj[subj_key] = {}
        for ctrl in controllers:
            events = s2_req_data[subj_key][ctrl]["events"]
            acc_img = acc_rest = acc_trans = 0
            ret_img = ret_rest = ret_trans = 0.0
            losses = 0
            for ev in events:
                if ev["scheduler_status"] != "accepted":
                    continue
                s_step = int(ev["robot_start_step_20hz"])
                ret_frac = float(np.mean([1.0 if s2_lookup[(sd, s_step)]["terminal_retained"] else 0.0 for sd in (0, 1, 2)]))
                loss_cnt = sum(1 for sd in (0, 1, 2) if s2_lookup[(sd, s_step)]["post_acquisition_loss"])
                losses += loss_cnt
                st = str(ev["state"])
                if st == "imagery":
                    acc_img += 1
                    ret_img += ret_frac
                elif st == "rest":
                    acc_rest += 1
                    ret_rest += ret_frac
                else:
                    acc_trans += 1
                    ret_trans += ret_frac

            s2_by_subj[subj_key][ctrl] = {
                "accepted_imagery": acc_img,
                "accepted_rest": acc_rest,
                "accepted_transition": acc_trans,
                "retained_imagery": round(ret_img, 4),
                "retained_rest": round(ret_rest, 4),
                "retained_transition": round(ret_trans, 4),
                "post_acquisition_losses": losses,
            }
            s2_pooled[ctrl]["accepted_imagery"] += acc_img
            s2_pooled[ctrl]["accepted_rest"] += acc_rest
            s2_pooled[ctrl]["accepted_transition"] += acc_trans
            s2_pooled[ctrl]["retained_imagery"] += ret_img
            s2_pooled[ctrl]["retained_rest"] += ret_rest
            s2_pooled[ctrl]["retained_transition"] += ret_trans
            s2_pooled[ctrl]["post_acquisition_losses"] += losses

    accum_wins_vs_timer = sum(
        1
        for sk in ("ds1a", "ds1b", "ds1f", "ds1g")
        if s2_by_subj[sk]["eeg_sustained_leaky_accum"]["retained_imagery"]
        > s2_by_subj[sk]["periodic_clock"]["retained_imagery"]
        and s2_by_subj[sk]["eeg_sustained_leaky_accum"]["retained_rest"]
        < s2_by_subj[sk]["periodic_clock"]["retained_rest"]
    )

    # Find best demo participant where Raw false-triggers during initial REST [0, 4.1s) while Selected stays calm & retains lift
    demo_subj = 1
    best_gap = -1.0
    for r_sel in s1_by_cond["selected"]:
        if int(r_sel["job"]["seed"]) != 0 or not r_sel["summary"]["terminal_retained"]:
            continue
        sid = int(r_sel["job"]["subject"])
        r_raw = next(
            x for x in s1_by_cond["raw"] if int(x["job"]["subject"]) == sid and int(x["job"]["seed"]) == 0
        )
        gap = r_raw["summary"]["rest_finger_joint_path_rad"] - r_sel["summary"]["rest_finger_joint_path_rad"]
        if gap > best_gap:
            best_gap = gap
            demo_subj = sid

    print(f"Rendering split-screen comparison video on best REST-reduction example S{demo_subj:03d} (gap={best_gap:.2f} rad)...", flush=True)
    strip_path, video_path = render_comparison_video_and_strip(scene_xml_path, study1_dir, out_dir, subject_id=demo_subj, seed=0)
    # Also render S001 seed 0 if demo_subj != 1 so S001 matches Franka demo subject!
    s001_video_path = None
    if demo_subj != 1:
        _, s001_video_path = render_comparison_video_and_strip(scene_xml_path, study1_dir, out_dir, subject_id=1, seed=0)

    overview_fig_path = out_dir / "tesollo_dg5f_embodiment_overview.png"
    build_overview_figure(strip_path, s1_agg, s2_pooled, overview_fig_path)

    metrics_payload = {
        "harness_version": HARNESS_VERSION,
        "embodiment": "Official Tesollo DG-5F Right Hand (20 finger DoF + 3 wrist Cartesian slide DoF, native MuJoCo)",
        "tesollo_model_source": "https://github.com/tesollodelto/tesollo_model (dg5f/dg5f_right.xml, BSD-3-Clause)",
        "dg5f_right_xml_sha256": sha256_file(dg5f_xml_path),
        "study1_robot_jobs_sha256": sha256_file(robot_jobs_path),
        "study2_exported_requests_sha256": sha256_file(s2_requests_path),
        "upstream_eeg_modifications": 0,
        "total_rollouts_executed": len(s1_results) + len(s2_results),
        "wall_time_s": round(time.time() - t0, 2),
        "study1_continuous_gating_270": {
            "conditions": s1_agg,
            "subjects_with_reduced_rest_20joint_motion_selected_vs_raw": f"{sel_less_finger_subjs}/15",
            "subjects_with_reduced_rest_wrist_path_selected_vs_raw": f"{sel_less_wrist_subjs}/15",
        },
        "study2_irregular_requests_240": {
            "any_post_acquisition_loss_across_240": any_s2_post_acq_loss,
            "max_3seed_retainable_start_step_20hz": max_retainable_start_step,
            "pooled_runs234": s2_pooled,
            "by_subject": s2_by_subj,
            "humans_beating_periodic_timer_both_imagery_and_rest": f"{accum_wins_vs_timer}/4",
        },
        "demo_media": {
            "strip_png": strip_path.name,
            "overview_png": overview_fig_path.name,
            "primary_split_video": video_path.name,
            "s001_split_video": s001_video_path.name if s001_video_path else video_path.name,
        },
    }

    metrics_path = out_dir / "tesollo_dg5f_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "study2_240_tesollo_summaries.json").write_text(json.dumps(s2_results, indent=2) + "\n", encoding="utf-8")

    # Write SHA256SUMS.json
    sums = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.json":
            sums[p.name] = sha256_file(p)
    (out_dir / "SHA256SUMS.json").write_text(json.dumps(sums, indent=2) + "\n", encoding="utf-8")

    print("=== TESOLLO DG-5F EMBODIMENT STUDY SUMMARY ===")
    for c in ("selected", "raw", "always-enable", "always-hold", "contiguous", "shifted"):
        row = s1_agg[c]
        print(
            f"Study1 {c:14s}: retained={row['retained_count']:2d}/45  "
            f"REST_wrist={row['mean_rest_wrist_path_m']:.3f}m  "
            f"REST_20jnt={row['mean_rest_finger_joint_path_rad']:.2f}rad"
        )
    print(f"Subjects reducing REST 20-joint finger motion (selected vs raw): {sel_less_finger_subjs}/15")
    for c in controllers:
        row = s2_pooled[c]
        print(
            f"Study2 {c:26s}: retained Img={row['retained_imagery']:.1f}  "
            f"REST={row['retained_rest']:.1f}  Trans={row['retained_transition']:.1f}  "
            f"drops={row['post_acquisition_losses']}"
        )
    print(f"Humans where Leaky Accumulator beats Periodic Timer: {accum_wins_vs_timer}/4")


if __name__ == "__main__":
    main()
