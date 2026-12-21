"""Unitree Go1 quadruped driven by MuJoCo Playground's pretrained joystick policy (ONNX)."""
import os

import mujoco
import numpy as np
import onnxruntime as ort

from .. import paths

ort.set_default_logger_severity(3)   # silence "GPU device discovery failed" on WSL
from ..arena import PUSHER
from .base import LeggedRobot

LEGS = ("FR", "FL", "RR", "RL")
JOINTS = [f"{leg}_{p}_joint" for leg in LEGS for p in ("hip", "thigh", "calf")]
ACTUATORS = [f"{leg}_{p}" for leg in LEGS for p in ("hip", "thigh", "calf")]
HOME = np.array([0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8])


class Go1(LeggedRobot):
    label = "Go1 quadruped"
    description = "Unitree Go1 - pretrained RL policy (MuJoCo Playground)"
    floor_friction = (0.6, 0.005, 0.0001)
    root_joint = "go1_root"
    follow_name = "trunk"
    joint_names = JOINTS
    actuator_names = ACTUATORS
    approach = 0.6
    front = 0.32
    cmd_limits = np.array([1.0, 0.4, 1.5])
    cmd_step = np.array([0.1, 0.0, 0.25])
    dt, decim, action_scale = 0.004, 5, 0.5

    def __init__(self):
        super().__init__()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.policy = ort.InferenceSession(str(paths.GO1_POLICY), so, providers=["CPUExecutionProvider"])

    def build_spec(self):
        spec = mujoco.MjSpec.from_file(str(paths.GO1_XML))
        spec.meshdir = str(paths.GO1_MESHES)
        for mesh in spec.meshes:
            mesh.file = os.path.basename(mesh.file)
        for key in list(spec.keys):
            spec.delete(key)
        trunk = spec.body("trunk")
        for j in spec.joints:          # the free joint is unnamed in the source XML
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                j.name = self.root_joint
        # The policy was trained with feet-only collisions. Let the body and legs touch the
        # ball and walls (never the floor), and add a front bumper at ball height.
        for g in spec.geoms:
            if g.group == 3 and g.name not in LEGS:
                g.contype, g.conaffinity = PUSHER["contype"], PUSHER["conaffinity"]
        trunk.add_geom(name="bumper", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.27, 0, -0.12],
                       size=[0.02, 0.13, 0.06], rgba=[0.9, 0.2, 0.2, 1], group=1, mass=0.01, **PUSHER)
        return spec

    def configure(self, m):
        m.opt.timestep = self.dt

    def reset(self, m, d):
        self.place(d, 0.278)
        d.qpos[self.jq] = HOME
        d.ctrl[self.act] = HOME
        self.last_action = np.zeros(12, np.float32)
        self.counter = 0
        self.cmd[:] = 0

    def control(self, m, d):
        self.counter += 1
        if self.counter % self.decim:
            return
        imu = d.site("imu").xmat.reshape(3, 3)
        obs = np.hstack([
            d.sensor("local_linvel").data,
            d.sensor("gyro").data,
            imu.T @ np.array([0, 0, -1.0]),
            d.qpos[self.jq] - HOME,
            d.qvel[self.jv],
            self.last_action,
            self.cmd,
        ]).astype(np.float32)
        act = self.policy.run(["continuous_actions"], {"obs": obs.reshape(1, -1)})[0][0]
        self.last_action = act.astype(np.float32)
        d.ctrl[self.act] = act * self.action_scale + HOME

    def fallen(self, d):
        return d.qpos[self.root_q + 2] < 0.12 or d.sensor("upvector").data[2] < 0.3
