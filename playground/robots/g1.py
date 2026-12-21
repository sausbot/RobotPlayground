"""Unitree G1 humanoid (12-dof legs) driven by Unitree's pretrained RL walking policy."""
import mujoco
import numpy as np
import torch
import yaml

from .. import paths
from .base import LeggedRobot

JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
          for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]


def _gravity(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


class G1(LeggedRobot):
    label = "G1 humanoid"
    description = "Unitree G1 - pretrained RL policy (unitree_rl_gym)"
    root_joint = "floating_base_joint"
    follow_name = "pelvis"
    joint_names = JOINTS
    actuator_names = JOINTS
    approach = 0.45
    front = 0.2
    cmd_limits = np.array([0.8, 0.3, 1.0])

    def __init__(self):
        super().__init__()
        cfg = yaml.safe_load(paths.G1_CONFIG.read_text())
        self.cfg = cfg
        self.dt = cfg["simulation_dt"]
        self.decim = cfg["control_decimation"]
        self.kps = np.array(cfg["kps"])
        self.kds = np.array(cfg["kds"])
        self.q0 = np.array(cfg["default_angles"], np.float32)
        self.cmd_scale = np.array(cfg["cmd_scale"], np.float32)
        self.policy = torch.jit.load(str(paths.G1_POLICY))

    def build_spec(self):
        return mujoco.MjSpec.from_file(str(paths.G1_XML))

    def configure(self, m):
        m.opt.timestep = self.dt

    def reset(self, m, d):
        self.place(d, 0.793)
        d.qpos[self.jq] = self.q0
        self.action = np.zeros(12, np.float32)
        self.target = self.q0.astype(np.float64)
        self.obs = np.zeros(self.cfg["num_obs"], np.float32)
        self.counter = 0
        self.cmd[:] = 0

    def control(self, m, d):
        q, v = d.qpos[self.jq], d.qvel[self.jv]
        d.ctrl[self.act] = (self.target - q) * self.kps - v * self.kds
        self.counter += 1
        if self.counter % self.decim:
            return
        s, o = self.cfg, self.obs
        phase = (self.counter * self.dt) % 0.8 / 0.8
        o[:3] = d.qvel[self.root_v + 3:self.root_v + 6] * s["ang_vel_scale"]
        o[3:6] = _gravity(d.qpos[self.root_q + 3:self.root_q + 7])
        o[6:9] = self.cmd * self.cmd_scale
        o[9:21] = (q - self.q0) * s["dof_pos_scale"]
        o[21:33] = v * s["dof_vel_scale"]
        o[33:45] = self.action
        o[45:47] = np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)
        with torch.no_grad():
            self.action = self.policy(torch.from_numpy(o).unsqueeze(0)).numpy().squeeze()
        self.target = self.action * s["action_scale"] + self.q0

    def fallen(self, d):
        return d.qpos[self.root_q + 2] < 0.45
