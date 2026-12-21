"""Smoke test: run Unitree's pretrained G1 walking policy in MuJoCo.

Adapted from third_party/unitree_rl_gym/deploy/deploy_mujoco/deploy_mujoco.py
without the legged_gym/Isaac Gym dependency.

    python scripts/g1_walk_test.py              # opens the viewer
    python scripts/g1_walk_test.py --headless   # benchmark: real-time factor + did it walk?
"""
import argparse
import pathlib
import time

import mujoco
import numpy as np
import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1] / "third_party" / "unitree_rl_gym"


def gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


class G1Walker:
    def __init__(self, cmd=(0.5, 0.0, 0.0)):
        cfg = yaml.safe_load((ROOT / "deploy/deploy_mujoco/configs/g1.yaml").read_text())
        sub = lambda s: s.replace("{LEGGED_GYM_ROOT_DIR}", str(ROOT))
        self.m = mujoco.MjModel.from_xml_path(sub(cfg["xml_path"]))
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = cfg["simulation_dt"]
        self.policy = torch.jit.load(sub(cfg["policy_path"]))
        self.decim = cfg["control_decimation"]
        self.kps = np.array(cfg["kps"], np.float32)
        self.kds = np.array(cfg["kds"], np.float32)
        self.q0 = np.array(cfg["default_angles"], np.float32)
        self.s = cfg
        self.cmd = np.array(cmd, np.float32)
        self.cmd_scale = np.array(cfg["cmd_scale"], np.float32)
        self.n = cfg["num_actions"]
        self.action = np.zeros(self.n, np.float32)
        self.obs = np.zeros(cfg["num_obs"], np.float32)
        self.target = self.q0.copy()
        self.counter = 0

    def step(self):
        d, s, n = self.d, self.s, self.n
        d.ctrl[:] = (self.target - d.qpos[7:]) * self.kps - d.qvel[6:] * self.kds
        mujoco.mj_step(self.m, d)
        self.counter += 1
        if self.counter % self.decim:
            return
        phase = (self.counter * self.m.opt.timestep) % 0.8 / 0.8
        o = self.obs
        o[:3] = d.qvel[3:6] * s["ang_vel_scale"]
        o[3:6] = gravity_orientation(d.qpos[3:7])
        o[6:9] = self.cmd * self.cmd_scale
        o[9:9 + n] = (d.qpos[7:] - self.q0) * s["dof_pos_scale"]
        o[9 + n:9 + 2 * n] = d.qvel[6:] * s["dof_vel_scale"]
        o[9 + 2 * n:9 + 3 * n] = self.action
        o[9 + 3 * n:9 + 3 * n + 2] = np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)
        with torch.no_grad():
            self.action = self.policy(torch.from_numpy(o).unsqueeze(0)).numpy().squeeze()
        self.target = self.action * s["action_scale"] + self.q0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=20.0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    w = G1Walker()

    if args.headless:
        steps = int(args.seconds / w.m.opt.timestep)
        t0 = time.perf_counter()
        for _ in range(steps):
            w.step()
        wall = time.perf_counter() - t0
        x, y, z = w.d.qpos[:3]
        print(f"sim {args.seconds:.0f}s in {wall:.1f}s wall -> real-time factor {args.seconds / wall:.1f}x")
        print(f"base ended at x={x:.2f} y={y:.2f} z={z:.2f}  ({'upright' if z > 0.5 else 'FELL'})")
        return

    import mujoco.viewer
    # Arrow keys drive the velocity command the policy was trained to follow.
    # Space = stop. (GLFW keycodes; the viewer passes them to key_callback.)
    w.cmd[:] = 0.0
    UP, DOWN, LEFT, RIGHT, SPACE = 265, 264, 263, 262, 32

    def on_key(key):
        if key == UP:
            w.cmd[0] = min(w.cmd[0] + 0.1, 0.8)
        elif key == DOWN:
            w.cmd[0] = max(w.cmd[0] - 0.1, -0.4)
        elif key == LEFT:
            w.cmd[2] = min(w.cmd[2] + 0.2, 1.0)
        elif key == RIGHT:
            w.cmd[2] = max(w.cmd[2] - 0.2, -1.0)
        elif key == SPACE:
            w.cmd[:] = 0.0
        else:
            return
        print(f"cmd: forward {w.cmd[0]:+.1f} m/s, turn {w.cmd[2]:+.1f} rad/s")

    print("Arrows: up/down = speed, left/right = turn, space = stop")
    with mujoco.viewer.launch_passive(w.m, w.d, key_callback=on_key) as v:
        while v.is_running():
            t = time.perf_counter()
            for _ in range(w.decim):
                w.step()
            v.sync()
            time.sleep(max(0.0, w.m.opt.timestep * w.decim - (time.perf_counter() - t)))


if __name__ == "__main__":
    main()
